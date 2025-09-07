import json
from typing import Dict, Any, List, Optional
from .base import BaseAgent, AgentConfig
from ..models.candidate import CandidateProfile
from ..models.session import Question, Response, InterviewSession
from ..models.topic import Topic, TopicPlan, TopicTransition, TopicStatus, TopicCategory
from ..utils.llm_client import LLMClient


class TopicManagerAgent(BaseAgent):
    def __init__(self, config: AgentConfig, llm_client: LLMClient):
        super().__init__(config)
        self.llm_client = llm_client
        
    async def process(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        action = input_data.get("action")
        
        if action == "create_topic_plan":
            return await self._create_topic_plan(input_data)
        elif action == "should_transition":
            return await self._should_transition_topic(input_data)
        elif action == "get_next_topic":
            return await self._get_next_topic(input_data)
        else:
            raise ValueError(f"Unknown action: {action}")
    
    async def _create_topic_plan(self, data: Dict[str, Any]) -> Dict[str, Any]:
        candidate: CandidateProfile = data["candidate"]
        total_duration = data.get("total_duration_minutes", 45)
        available_topics = data.get("available_topics", [])
        settings = data.get("settings", {})
        
        prompt = self._build_topic_plan_prompt(candidate, total_duration, available_topics)
        
        response_format = {
            "topics": [
                {
                    "name": "string",
                    "description": "string", 
                    "category": "technical|behavioral|system_design|coding",
                    "difficulty": "low|medium|high",
                    "time_allocation_minutes": "number",
                    "priority": "number"
                }
            ],
            "reasoning": "string"
        }
        
        result = await self.execute_with_retry(
            self.llm_client.generate_structured_response,
            [{"role": "user", "content": prompt}],
            response_format,
            temperature=self.config.temperature
        )
        
        topics = []
        for topic_data in result["topics"]:
            topic = Topic(
                name=topic_data["name"],
                description=topic_data["description"],
                category=TopicCategory(topic_data["category"]),
                difficulty=topic_data["difficulty"],
                time_allocation_minutes=topic_data["time_allocation_minutes"],
                priority=topic_data["priority"]
            )
            topics.append(topic)
        
        topic_plan = TopicPlan(topics=topics, total_duration_minutes=total_duration)
        
        return {
            "topic_plan": topic_plan,
            "reasoning": result["reasoning"]
        }
    
    async def _should_transition_topic(self, data: Dict[str, Any]) -> Dict[str, Any]:
        current_topic: Topic = data["current_topic"]
        session: InterviewSession = data["session"]
        time_spent_minutes: float = data["time_spent_minutes"]
        recent_responses: List[Response] = data.get("recent_responses", [])
        
        prompt = self._build_transition_prompt(current_topic, session, time_spent_minutes, recent_responses)
        
        response_format = {
            "should_transition": "boolean",
            "confidence": "number",
            "reasoning": "string",
            "suggested_next_topic": "string"
        }
        
        result = await self.execute_with_retry(
            self.llm_client.generate_structured_response,
            [{"role": "user", "content": prompt}],
            response_format,
            temperature=self.config.temperature
        )
        
        transition = None
        if result["should_transition"]:
            transition = TopicTransition(
                from_topic=current_topic.name,
                to_topic=result["suggested_next_topic"],
                reason=result["reasoning"],
                confidence_score=result["confidence"]
            )
        
        return {
            "should_transition": result["should_transition"],
            "transition": transition,
            "confidence": result["confidence"],
            "reasoning": result["reasoning"]
        }
    
    async def _get_next_topic(self, data: Dict[str, Any]) -> Dict[str, Any]:
        topic_plan: TopicPlan = data["topic_plan"]
        session: InterviewSession = data["session"]
        completed_topics: List[str] = data.get("completed_topics", [])
        
        remaining_time = data.get("remaining_time_minutes", 30)
        
        for topic_name in completed_topics:
            topic_plan.mark_topic_completed(topic_name)
        
        next_topic = topic_plan.get_next_topic()
        
        if next_topic and remaining_time < next_topic.time_allocation_minutes:
            available_topics = [t for t in topic_plan.topics 
                              if t.status == TopicStatus.PENDING and t.time_allocation_minutes <= remaining_time]
            if available_topics:
                next_topic = min(available_topics, key=lambda t: t.time_allocation_minutes)
        
        return {
            "next_topic": next_topic,
            "remaining_topics": len([t for t in topic_plan.topics if t.status == TopicStatus.PENDING]),
            "estimated_remaining_time": sum(t.time_allocation_minutes for t in topic_plan.topics if t.status == TopicStatus.PENDING)
        }
    
    def _build_topic_plan_prompt(self, candidate: CandidateProfile, total_duration: int, available_topics: List[Dict]) -> str:
        available_topics_text = "\n".join([f"- {t.get('name', '')}: {t.get('description', '')}" for t in available_topics])
        
        return f"""
You are creating an interview topic plan for a candidate. Design a balanced interview covering key areas.

CANDIDATE PROFILE:
- Position: {candidate.target_position}
- Experience: {candidate.years_experience} years
- Seniority: {candidate.seniority_level}
- Skills: {', '.join(candidate.skills)}

JOB REQUIREMENTS:
{candidate.job_description}

INTERVIEW CONSTRAINTS:
- Total Duration: {total_duration} minutes
- Must include both technical and behavioral topics
- Allocate time based on candidate seniority and role requirements

AVAILABLE TOPICS:
{available_topics_text}

CREATE A TOPIC PLAN:
1. Select 4-6 relevant topics from the available topics or create new ones
2. Allocate time appropriately (behavioral: 10-15min, technical: 5-15min each)
3. Set priorities (1-10, higher = more important)
4. Ensure difficulty matches candidate level
5. Cover core job requirements

For senior roles, include system design. For all roles, include behavioral questions about teamwork/leadership.
"""
    
    def _build_transition_prompt(self, current_topic: Topic, session: InterviewSession, time_spent: float, recent_responses: List[Response]) -> str:
        responses_summary = "\n".join([f"- Response {i+1}: {r.text[:100]}..." for i, r in enumerate(recent_responses[-2:])])
        
        return f"""
Evaluate whether to transition from the current interview topic.

CURRENT TOPIC: {current_topic.name}
- Description: {current_topic.description}
- Allocated Time: {current_topic.time_allocation_minutes} minutes
- Time Spent: {time_spent:.1f} minutes
- Difficulty: {current_topic.difficulty}

RECENT RESPONSES:
{responses_summary}

SESSION CONTEXT:
- Total Questions Asked: {len(session.questions)}
- Session Duration: {session.duration_minutes:.1f} minutes (if available)

TRANSITION CRITERIA:
1. Time spent >= allocated time
2. Topic has been sufficiently explored 
3. Candidate is struggling and needs easier topic
4. Candidate is excelling and needs harder challenge
5. Natural conversation break occurred

Determine if we should move to the next topic and suggest what topic to transition to.
"""