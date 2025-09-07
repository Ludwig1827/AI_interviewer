from datetime import datetime
from enum import Enum
from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field


class TopicStatus(str, Enum):
    PENDING = "pending"
    ACTIVE = "active"
    COMPLETED = "completed"
    SKIPPED = "skipped"


class TopicCategory(str, Enum):
    TECHNICAL = "technical"
    BEHAVIORAL = "behavioral"
    SYSTEM_DESIGN = "system_design"
    CODING = "coding"
    MIXED = "mixed"


class Topic(BaseModel):
    name: str
    description: str
    category: TopicCategory
    difficulty: str = Field(default="medium")  # low, medium, high
    time_allocation_minutes: int = Field(default=10)
    priority: int = Field(default=1, ge=1, le=10)
    prerequisites: List[str] = Field(default_factory=list)
    learning_objectives: List[str] = Field(default_factory=list)
    sample_questions: List[str] = Field(default_factory=list)
    status: TopicStatus = TopicStatus.PENDING
    
    @property
    def estimated_questions(self) -> int:
        return max(1, self.time_allocation_minutes // 5)


class TopicTransition(BaseModel):
    from_topic: Optional[str]
    to_topic: str
    reason: str
    confidence_score: float = Field(ge=0, le=1)
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    
    class Config:
        json_encoders = {
            datetime: lambda v: v.isoformat()
        }


class TopicPlan(BaseModel):
    topics: List[Topic]
    total_duration_minutes: int
    created_at: datetime = Field(default_factory=datetime.utcnow)
    
    @property
    def estimated_total_questions(self) -> int:
        return sum(topic.estimated_questions for topic in self.topics)
    
    def get_next_topic(self, current_topic: Optional[str] = None) -> Optional[Topic]:
        pending_topics = [t for t in self.topics if t.status == TopicStatus.PENDING]
        if not pending_topics:
            return None
        
        return sorted(pending_topics, key=lambda t: (-t.priority, t.name))[0]
    
    def mark_topic_completed(self, topic_name: str) -> None:
        for topic in self.topics:
            if topic.name == topic_name:
                topic.status = TopicStatus.COMPLETED
                break