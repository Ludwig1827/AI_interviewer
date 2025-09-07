import asyncio
import time
from datetime import datetime
from typing import Dict, Any, List, Optional
from .base import BaseAgent, AgentConfig
from .interviewer import InterviewerAgent
from .topic_manager import TopicManagerAgent
from .evaluator import EvaluatorAgent
from ..models.candidate import CandidateProfile
from ..models.session import InterviewSession, Question, Response, SessionStatus
from ..models.topic import TopicPlan, Topic, TopicStatus, TopicCategory
from ..utils.llm_client import LLMClient


class OrchestratorAgent(BaseAgent):
    def __init__(
        self,
        config: AgentConfig,
        llm_client: LLMClient,
        interviewer: InterviewerAgent,
        topic_manager: TopicManagerAgent,
        evaluator: EvaluatorAgent
    ):
        super().__init__(config)
        self.llm_client = llm_client
        self.interviewer = interviewer
        self.topic_manager = topic_manager
        self.evaluator = evaluator
        
        self.session: Optional[InterviewSession] = None
        self.topic_plan: Optional[TopicPlan] = None
        self.current_topic: Optional[Topic] = None
        self.topic_start_time: Optional[float] = None
        
    async def process(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        action = input_data.get("action")
        
        if action == "start_interview":
            return await self._start_interview(input_data)
        elif action == "get_next_question":
            return await self._get_next_question(input_data)
        elif action == "process_response":
            return await self._process_response(input_data)
        elif action == "end_interview":
            return await self._end_interview(input_data)
        else:
            raise ValueError(f"Unknown action: {action}")
    
    async def _start_interview(self, data: Dict[str, Any]) -> Dict[str, Any]:
        candidate: CandidateProfile = data["candidate"]
        duration_minutes = data.get("duration_minutes", 45)
        settings: Dict[str, Any] = data.get("settings", {})
        
        # Store settings for use throughout the interview
        self.settings = settings
        
        self.session = InterviewSession(
            candidate_name=candidate.name,
            position=candidate.target_position,
            status=SessionStatus.IN_PROGRESS,
            started_at=datetime.utcnow()
        )
        
        # Create a simple generic topic plan based on settings
        self.topic_plan = self._create_settings_based_topic_plan(settings, duration_minutes)
        
        # Get the first generic topic
        next_topic_result = self._get_generic_topic(settings)
        
        self.current_topic = next_topic_result["next_topic"]
        if self.current_topic:
            self.current_topic.status = TopicStatus.ACTIVE
            self.session.current_topic = self.current_topic.name
            self.topic_start_time = time.time()
        
        return {
            "session": self.session,
            "topic_plan": self.topic_plan,
            "current_topic": self.current_topic,
            "message": f"Interview started for {candidate.name}. Current topic: {self.current_topic.name if self.current_topic else 'None'}"
        }
    
    async def _get_next_question(self, data: Dict[str, Any]) -> Dict[str, Any]:
        if not self.session or not self.current_topic:
            raise ValueError("No active interview session")
        
        candidate: CandidateProfile = data["candidate"]
        
        question_result = await self.interviewer.process({
            "action": "generate_question",
            "candidate": candidate,
            "topic": self.current_topic,
            "previous_questions": self.session.questions,
            "settings": getattr(self, 'settings', {})
        })
        
        question: Question = question_result["question"]
        self.session.questions.append(question)
        
        return {
            "question": question,
            "current_topic": self.current_topic.name,
            "topic_time_spent": self._get_topic_time_spent(),
            "topic_time_allocated": self.current_topic.time_allocation_minutes,
            "context": question_result.get("context", "")
        }
    
    async def _process_response(self, data: Dict[str, Any]) -> Dict[str, Any]:
        if not self.session or not self.current_topic:
            raise ValueError("No active interview session")
        
        response_text: str = data["response_text"]
        question_id: str = data["question_id"]
        candidate: CandidateProfile = data["candidate"]
        
        question = next((q for q in self.session.questions if q.id == question_id), None)
        if not question:
            raise ValueError(f"Question {question_id} not found")
        
        response = Response(
            question_id=question_id,
            text=response_text,
            duration_seconds=data.get("duration_seconds", 60)
        )
        self.session.responses.append(response)
        
        evaluation_result = await self.evaluator.process({
            "action": "evaluate_response",
            "question": question,
            "response": response,
            "candidate": candidate,
            "settings": getattr(self, 'settings', {})
        })
        
        evaluation = evaluation_result["evaluation"]
        self.session.evaluations.append(evaluation)
        
        should_transition = await self._should_transition_topic(candidate)
        
        follow_up_result = None
        if not should_transition:
            follow_up_result = await self.interviewer.process({
                "action": "generate_follow_up",
                "original_question": question,
                "candidate_response": response_text,
                "candidate": candidate
            })
        
        return {
            "evaluation": evaluation,
            "should_transition": should_transition,
            "follow_up": follow_up_result,
            "session_summary": {
                "total_questions": len(self.session.questions),
                "current_topic": self.current_topic.name if self.current_topic else "Unknown",
                "time_in_topic": self._get_topic_time_spent(),
                "average_score": self.session.average_score
            }
        }
    
    async def _should_transition_topic(self, candidate: CandidateProfile) -> bool:
        if not self.current_topic or not self.session:
            return False
        
        time_spent = self._get_topic_time_spent()
        recent_responses = self.session.responses[-2:]  # Last 2 responses
        
        transition_result = await self.topic_manager.process({
            "action": "should_transition",
            "current_topic": self.current_topic,
            "session": self.session,
            "time_spent_minutes": time_spent,
            "recent_responses": recent_responses
        })
        
        if transition_result["should_transition"]:
            self.current_topic.status = TopicStatus.COMPLETED
            
            next_topic_result = await self.topic_manager.process({
                "action": "get_next_topic",
                "topic_plan": self.topic_plan,
                "session": self.session,
                "completed_topics": [self.current_topic.name],
                "remaining_time_minutes": self._get_remaining_session_time()
            })
            
            self.current_topic = next_topic_result["next_topic"]
            if self.current_topic:
                self.current_topic.status = TopicStatus.ACTIVE
                self.session.current_topic = self.current_topic.name
                self.topic_start_time = time.time()
            
            return True
        
        return False
    
    async def _end_interview(self, data: Dict[str, Any]) -> Dict[str, Any]:
        if not self.session:
            raise ValueError("No active interview session")
        
        candidate: CandidateProfile = data["candidate"]
        
        self.session.status = SessionStatus.COMPLETED
        self.session.completed_at = datetime.utcnow()
        
        if self.current_topic:
            self.current_topic.status = TopicStatus.COMPLETED
        
        feedback_result = await self.evaluator.process({
            "action": "generate_feedback",
            "evaluations": self.session.evaluations,
            "candidate": candidate,
            "questions": self.session.questions
        })
        
        final_evaluation_result = await self.evaluator.process({
            "action": "final_evaluation",
            "evaluations": self.session.evaluations,
            "candidate": candidate,
            "session_duration": self.session.duration_minutes or 0
        })
        
        return {
            "session": self.session,
            "feedback_summary": feedback_result["feedback_summary"],
            "final_evaluation": final_evaluation_result,
            "metrics": {
                "total_questions": len(self.session.questions),
                "total_responses": len(self.session.responses),
                "session_duration": self.session.duration_minutes,
                "topics_covered": len([t for t in self.topic_plan.topics if t.status == TopicStatus.COMPLETED]),
                "average_score": self.session.average_score
            }
        }
    
    def _create_settings_based_topic_plan(self, settings: Dict[str, Any], duration_minutes: int) -> 'TopicPlan':
        """Create a generic topic plan that works with settings-based question generation"""
        interview_type = settings.get("interviewType", "technical")
        
        # Create a single generic topic that allows flexible question types
        generic_topic = Topic(
            name=f"{interview_type.title()} Interview Questions",
            description=f"Questions for {interview_type} interview based on configured settings",
            category=TopicCategory.MIXED,  # Allow mixed types
            difficulty=settings.get("difficultyLevel", "medium"),
            time_allocation_minutes=duration_minutes,
            priority=1,
            status=TopicStatus.PENDING
        )
        
        topic_plan = TopicPlan(
            candidate_name=self.session.candidate_name if self.session else "Unknown",
            total_duration_minutes=duration_minutes,
            topics=[generic_topic]
        )
        
        return topic_plan
    
    def _get_generic_topic(self, settings: Dict[str, Any]) -> Dict[str, Any]:
        """Get a generic topic for settings-based question generation"""
        return {
            "next_topic": self.topic_plan.topics[0] if self.topic_plan.topics else None
        }

    def _get_topic_time_spent(self) -> float:
        if not self.topic_start_time:
            return 0.0
        return (time.time() - self.topic_start_time) / 60.0  # Convert to minutes
    
    def _get_remaining_session_time(self) -> float:
        if not self.session or not self.session.started_at:
            return 30.0  # Default fallback
        
        elapsed_minutes = (datetime.utcnow() - self.session.started_at).total_seconds() / 60.0
        return max(0, 45 - elapsed_minutes)  # Assuming 45-minute interviews
    
    def _get_default_topics(self) -> List[Dict[str, Any]]:
        return [
            {"name": "System Design", "description": "Scalable architecture design"},
            {"name": "Python Programming", "description": "Core Python concepts and best practices"},
            {"name": "Database Design", "description": "SQL, NoSQL, optimization"},
            {"name": "AWS/Cloud", "description": "Cloud services and deployment"},
            {"name": "Behavioral", "description": "Leadership and collaboration"},
            {"name": "Problem Solving", "description": "Algorithmic thinking and approach"}
        ]