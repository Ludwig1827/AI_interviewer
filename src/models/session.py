from datetime import datetime
from enum import Enum
from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field
import uuid


class QuestionType(str, Enum):
    TECHNICAL = "technical"
    BEHAVIORAL = "behavioral" 
    SYSTEM_DESIGN = "system_design"
    CODING = "coding"


class DifficultyLevel(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class Question(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    text: str
    type: QuestionType
    topic: str
    difficulty: DifficultyLevel
    expected_duration_minutes: int = Field(default=5)
    follow_up_questions: List[str] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=datetime.utcnow)


class Response(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    question_id: str
    text: str
    duration_seconds: int
    created_at: datetime = Field(default_factory=datetime.utcnow)


class EvaluationCriteria(BaseModel):
    """Detailed scores for each evaluation criterion"""
    # Clarity of Thought sub-scores
    understanding_question: float = Field(ge=0, le=10, description="Did they understand the question correctly?")
    logical_structure: float = Field(ge=0, le=10, description="Did they structure their answer logically?")
    confirmation_clarity: float = Field(ge=0, le=10, description="Did they restate/confirm to avoid misunderstandings?")
    
    # Depth of Knowledge sub-scores  
    relevant_knowledge: float = Field(ge=0, le=10, description="Did they demonstrate relevant knowledge?")
    trade_off_awareness: float = Field(ge=0, le=10, description="Did they show awareness of trade-offs and alternatives?")
    real_world_application: float = Field(ge=0, le=10, description="Could they connect to real-world applications?")
    
    # Problem-Solving Approach sub-scores
    problem_breakdown: float = Field(ge=0, le=10, description="Did they break down the problem into smaller parts?")
    edge_case_consideration: float = Field(ge=0, le=10, description="Did they consider edge cases or exceptions?")
    efficiency_thinking: float = Field(ge=0, le=10, description="Did they think about efficiency, scalability, maintainability?")
    
    # Communication Skills sub-scores
    clear_concise_explanation: float = Field(ge=0, le=10, description="Was explanation clear and concise, avoiding rambling?")
    use_of_examples: float = Field(ge=0, le=10, description="Did they use examples, analogies, or visuals appropriately?")
    collaborative_approach: float = Field(ge=0, le=10, description="Did they check in with interviewer (collaborative vs monologue)?")
    
    # Accuracy & Correctness sub-scores
    factual_correctness: float = Field(ge=0, le=10, description="Was the content factually correct?")
    direct_relevance: float = Field(ge=0, le=10, description="Did they address the question directly, without going off-topic?")
    appropriate_confidence: float = Field(ge=0, le=10, description="Did they avoid overconfidence and show appropriate humility?")


class Evaluation(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    response_id: str
    
    # Main criterion scores (calculated from sub-scores)
    clarity_of_thought_score: float = Field(ge=0, le=10)
    depth_of_knowledge_score: float = Field(ge=0, le=10)
    problem_solving_approach_score: float = Field(ge=0, le=10)
    communication_skills_score: float = Field(ge=0, le=10)
    accuracy_correctness_score: float = Field(ge=0, le=10)
    overall_score: float = Field(ge=0, le=10)
    
    # Detailed sub-scores
    detailed_criteria: EvaluationCriteria
    
    # Feedback and recommendations
    feedback: str
    strengths: List[str] = Field(default_factory=list)
    areas_for_improvement: List[str] = Field(default_factory=list)
    
    # Legacy compatibility (computed from new scores for backward compatibility)
    @property
    def technical_score(self) -> float:
        """Legacy compatibility: maps to depth_of_knowledge + problem_solving + accuracy"""
        return (self.depth_of_knowledge_score + self.problem_solving_approach_score + self.accuracy_correctness_score) / 3
    
    @property
    def communication_score(self) -> float:
        """Legacy compatibility: maps to communication_skills + clarity_of_thought"""
        return (self.communication_skills_score + self.clarity_of_thought_score) / 2
    
    @property
    def completeness_score(self) -> float:
        """Legacy compatibility: maps to problem_solving + accuracy"""
        return (self.problem_solving_approach_score + self.accuracy_correctness_score) / 2
    
    created_at: datetime = Field(default_factory=datetime.utcnow)


class SessionStatus(str, Enum):
    PENDING = "pending"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    TERMINATED = "terminated"


class InterviewSession(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    candidate_name: str
    position: str
    status: SessionStatus = SessionStatus.PENDING
    current_topic: Optional[str] = None
    questions: List[Question] = Field(default_factory=list)
    responses: List[Response] = Field(default_factory=list) 
    evaluations: List[Evaluation] = Field(default_factory=list)
    session_metadata: Dict[str, Any] = Field(default_factory=dict)
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    created_at: datetime = Field(default_factory=datetime.utcnow)
    
    @property
    def duration_minutes(self) -> Optional[float]:
        if self.started_at and self.completed_at:
            return (self.completed_at - self.started_at).total_seconds() / 60
        elif self.started_at:
            return (datetime.utcnow() - self.started_at).total_seconds() / 60
        return None
    
    @property
    def average_score(self) -> Optional[float]:
        if not self.evaluations:
            return None
        return sum(eval.overall_score for eval in self.evaluations) / len(self.evaluations)