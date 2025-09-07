import json
from datetime import datetime
from typing import Dict, Any, List
from .base import BaseAgent, AgentConfig
from ..models.candidate import CandidateProfile
from ..models.session import Question, QuestionType, DifficultyLevel
from ..models.topic import Topic
from ..utils.llm_client import LLMClient


class InterviewerAgent(BaseAgent):
    def __init__(self, config: AgentConfig, llm_client: LLMClient):
        super().__init__(config)
        self.llm_client = llm_client
        
    async def process(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        action = input_data.get("action")
        
        if action == "generate_question":
            return await self._generate_question(input_data)
        elif action == "generate_follow_up":
            return await self._generate_follow_up(input_data)
        else:
            raise ValueError(f"Unknown action: {action}")
    
    async def _generate_question(self, data: Dict[str, Any]) -> Dict[str, Any]:
        candidate: CandidateProfile = data["candidate"]
        topic: Topic = data["topic"]
        previous_questions: List[Question] = data.get("previous_questions", [])
        settings = data.get("settings", {})
        
        # Determine target question type based on settings
        target_question_type, categories = self._select_question_type_from_settings(settings, previous_questions)
        
        prompt = self._build_question_prompt(candidate, topic, previous_questions, settings, target_question_type, categories)
        
        response_format = {
            "question": "string",
            "type": "technical|behavioral|system_design|coding",
            "difficulty": "low|medium|high",
            "expected_duration_minutes": "number",
            "context": "string",
            "specific_category": "string"
        }
        
        # Use settings for temperature if available
        temperature = settings.get("creativity", self.config.temperature) if settings else self.config.temperature
        
        result = await self.execute_with_retry(
            self.llm_client.generate_structured_response,
            [{"role": "user", "content": prompt}],
            response_format,
            temperature=temperature
        )
        
        # Override difficulty if specified in settings
        difficulty = self._get_difficulty_from_settings(settings, result["type"], result["difficulty"])
        
        question = Question(
            text=result["question"],
            type=QuestionType(result["type"]),
            topic=topic.name,
            difficulty=DifficultyLevel(difficulty),
            expected_duration_minutes=result["expected_duration_minutes"]
        )
        
        return {
            "question": question,
            "context": result["context"],
            "category": result.get("specific_category", "")
        }
    
    async def _generate_follow_up(self, data: Dict[str, Any]) -> Dict[str, Any]:
        original_question: Question = data["original_question"]
        candidate_response: str = data["candidate_response"]
        candidate: CandidateProfile = data["candidate"]
        
        prompt = self._build_follow_up_prompt(original_question, candidate_response, candidate)
        
        response_format = {
            "follow_up_question": "string",
            "should_ask": "boolean",
            "reasoning": "string"
        }
        
        result = await self.execute_with_retry(
            self.llm_client.generate_structured_response,
            [{"role": "user", "content": prompt}],
            response_format,
            temperature=self.config.temperature
        )
        
        follow_up = None
        if result["should_ask"]:
            follow_up = Question(
                text=result["follow_up_question"],
                type=original_question.type,
                topic=original_question.topic,
                difficulty=original_question.difficulty,
                expected_duration_minutes=3
            )
        
        return {
            "follow_up_question": follow_up,
            "should_ask": result["should_ask"],
            "reasoning": result["reasoning"]
        }
    
    def _select_question_type_from_settings(self, settings: Dict[str, Any], previous_questions: List[Question]) -> tuple:
        """Select question type based on settings and distribution weights"""
        question_types = settings.get("questionTypes", [])
        if not question_types:
            return "technical", []
        
        # Count questions by type so far
        type_counts = {}
        for q in previous_questions:
            type_counts[q.type.value] = type_counts.get(q.type.value, 0) + 1
        
        # Find the type that needs more questions based on weights
        enabled_types = [qt for qt in question_types if qt.get("enabled", True)]
        if not enabled_types:
            return "technical", []
        
        # Select type with highest weight that hasn't exceeded its max
        best_type = None
        best_score = -1
        
        for qt in enabled_types:
            current_count = type_counts.get(qt["questionType"], 0)
            max_questions = qt.get("maxQuestions", 3)
            weight = qt.get("weightPercentage", 25)
            
            # Skip if we've reached the max for this type
            if current_count >= max_questions:
                continue
                
            # Calculate need score (weight - usage)
            usage_percentage = (current_count / max(len(previous_questions), 1)) * 100 if previous_questions else 0
            need_score = weight - usage_percentage
            
            if need_score > best_score:
                best_score = need_score
                best_type = qt
        
        if best_type:
            return best_type["questionType"], best_type.get("categories", [])
        else:
            return enabled_types[0]["questionType"], enabled_types[0].get("categories", [])
    
    def _get_difficulty_from_settings(self, settings: Dict[str, Any], question_type: str, default_difficulty: str) -> str:
        """Get difficulty override from settings for specific question type"""
        question_types = settings.get("questionTypes", [])
        for qt in question_types:
            if qt["questionType"] == question_type and qt.get("difficultyOverride"):
                return qt["difficultyOverride"]
        
        # Fallback to global difficulty setting
        return settings.get("difficultyLevel", default_difficulty)

    def _build_question_prompt(self, candidate: CandidateProfile, topic: Topic, previous_questions: List[Question], 
                              settings: Dict[str, Any], target_type: str, categories: List[str]) -> str:
        previous_q_text = "\n".join([f"- {q.text}" for q in previous_questions[-3:]])
        
        # Build settings-specific instructions
        settings_instructions = self._build_settings_instructions(settings, target_type, categories)
        
        return f"""
You are an experienced interviewer conducting a mock interview. Generate a question based on the specific settings and requirements below:

INTERVIEW SESSION INFO:
- Generation Timestamp: {datetime.now().isoformat()}
- Question Count: {len(previous_questions) + 1}
- Target Type: {target_type}

CANDIDATE PROFILE:
- Name: {candidate.name}
- Position: {candidate.target_position}
- Experience: {candidate.years_experience} years
- Seniority: {candidate.seniority_level}
- Skills: {', '.join(candidate.skills)}

JOB REQUIREMENTS:
{candidate.job_description}

CURRENT TOPIC: {topic.name}
Topic Description: {topic.description}
Topic Category: {topic.category}
Target Difficulty: {topic.difficulty}

PREVIOUS QUESTIONS (last 3):
{previous_q_text}

QUESTION TYPE REQUIREMENTS:
Target Type: {target_type}
Specific Categories to Focus On: {', '.join(categories)}

{settings_instructions}

CORE INSTRUCTIONS:
1. Generate a question that MUST be of type: {target_type}
2. Focus on the specified categories: {', '.join(categories) if categories else 'general topics'}
3. Avoid repeating similar questions from the previous questions list
4. Make it challenging but appropriate for their experience level
5. Consider the job requirements when crafting the question
6. The question should be clear, specific, and help assess the candidate's fit for the role

The question should align with the interview settings and help evaluate the candidate according to the configured criteria.
"""
    
    def _build_settings_instructions(self, settings: Dict[str, Any], target_type: str, categories: List[str]) -> str:
        """Build type-specific instructions based on settings"""
        instructions = []
        
        interview_type = settings.get("interviewType", "technical")
        interviewer_style = settings.get("interviewerStyle", "friendly")
        
        # Style instructions
        style_map = {
            "friendly": "Be encouraging and supportive in your question framing",
            "challenging": "Create challenging scenarios that test limits",
            "neutral": "Maintain a professional, straightforward approach",
            "supportive": "Provide helpful context and guidance in the question"
        }
        instructions.append(style_map.get(interviewer_style, "Maintain a professional approach"))
        
        # Type-specific instructions
        if target_type == "behavioral":
            instructions.append("Focus on STAR method scenarios (Situation, Task, Action, Result)")
            if "leadership" in categories:
                instructions.append("Ask about leadership challenges, team management, or decision-making")
            if "teamwork" in categories:
                instructions.append("Focus on collaboration, communication, or conflict resolution")
                
        elif target_type == "technical":
            instructions.append("Focus on technical knowledge, concepts, and best practices")
            tech_focus = settings.get("technologyFocus", [])
            if tech_focus:
                instructions.append(f"Emphasize these technologies: {', '.join(tech_focus)}")
                
        elif target_type == "system_design":
            instructions.append("Present a realistic system design scenario with scale requirements")
            if "scalability" in categories:
                instructions.append("Focus on scalability challenges and solutions")
                
        elif target_type == "coding":
            instructions.append("Present a coding problem that requires algorithmic thinking")
            if "algorithms" in categories:
                instructions.append("Focus on algorithmic complexity and optimization")
        
        # Additional settings-based instructions
        if settings.get("timePressure"):
            instructions.append("Frame the question as time-sensitive or urgent")
            
        excluded_topics = settings.get("excludedTopics", [])
        if excluded_topics:
            instructions.append(f"Avoid these topics: {', '.join(excluded_topics)}")
        
        return "ADDITIONAL INSTRUCTIONS:\n" + "\n".join(f"- {inst}" for inst in instructions)
    
    def _build_follow_up_prompt(self, question: Question, response: str, candidate: CandidateProfile) -> str:
        return f"""
You are evaluating whether to ask a follow-up question based on a candidate's response.

ORIGINAL QUESTION: {question.text}
CANDIDATE RESPONSE: {response}

CANDIDATE CONTEXT:
- Seniority: {candidate.seniority_level}
- Experience: {candidate.years_experience} years

GUIDELINES FOR FOLLOW-UP:
1. Ask follow-up if the response is incomplete, unclear, or surface-level
2. Ask follow-up if you can dive deeper into their technical knowledge
3. Don't ask follow-up if the response is comprehensive and demonstrates competency
4. Don't ask follow-up if time would be better spent on other topics
5. For senior candidates, expect more detailed responses

Determine if a follow-up question would be valuable and what it should be.
"""