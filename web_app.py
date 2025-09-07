#!/usr/bin/env python3
"""
FastAPI Web Application for AI Mock Interview Coach
Provides REST API endpoints for the interview system
"""

import asyncio
import uuid
from typing import Dict, Optional, List
from pathlib import Path
import sys

from fastapi import FastAPI, HTTPException, UploadFile, File, Form
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import PyPDF2
import io

# Add src to Python path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from src.models.candidate import CandidateProfile
from src.models.session import Question, Response
from src.agents.base import AgentConfig
from src.agents.interviewer import InterviewerAgent
from src.agents.topic_manager import TopicManagerAgent
from src.agents.evaluator import EvaluatorAgent
from src.agents.orchestrator import OrchestratorAgent
from src.utils.llm_client import LLMClient
from src.utils.logger import setup_logger
from src.utils.config import load_config

# Initialize FastAPI app
app = FastAPI(
    title="AI Mock Interview Coach",
    description="Web-based intelligent technical interview system",
    version="1.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global state for interview sessions and settings
interview_sessions: Dict[str, Dict] = {}
user_settings: Dict[str, Dict] = {}

# Initialize system components
config = load_config()
logger = setup_logger(level=config["log_level"])

llm_client = LLMClient(
    api_key=config["openai_api_key"],
    model=config["model"]
)

agent_config = AgentConfig(
    name="web_interview_system",
    model=config["model"],
    temperature=config["temperature"],
    max_tokens=config["max_tokens"],
    timeout_seconds=config["timeout"],
    max_retries=config["max_retries"]
)

interviewer = InterviewerAgent(agent_config, llm_client)
topic_manager = TopicManagerAgent(agent_config, llm_client)
evaluator = EvaluatorAgent(agent_config, llm_client)
orchestrator = OrchestratorAgent(agent_config, llm_client, interviewer, topic_manager, evaluator)


# Pydantic models for API requests/responses
class CandidateProfileRequest(BaseModel):
    name: str
    resume_text: str
    job_description: str


class InterviewStartRequest(BaseModel):
    candidate: CandidateProfileRequest
    duration_minutes: Optional[int] = 45


class ResponseSubmissionRequest(BaseModel):
    session_id: str
    question_id: str
    response_text: Optional[str] = None
    response_audio: Optional[str] = None  # Base64 encoded audio data
    audio_format: Optional[str] = None   # e.g., "audio/webm", "audio/mp4"
    audio_duration: Optional[float] = None  # Duration in seconds
    response_type: str = "text"  # "text" or "audio"
    duration_seconds: Optional[int] = 60


class QuestionTypeConfig(BaseModel):
    question_type: str
    weight_percentage: int = 25
    enabled: bool = True
    difficulty_override: Optional[str] = None
    max_questions: int = 3
    
class InterviewSettings(BaseModel):
    interview_type: str = "technical"
    position_type: str = "software-engineer"
    technology_focus: List[str] = ["python"]
    experience_level: str = "mid"
    difficulty_level: str = "medium"
    duration: int = 45
    questions_per_topic: int = 2
    ai_model: str = "gpt-4o-mini"
    interviewer_style: str = "friendly"
    creativity: float = 0.7
    detailed_feedback: bool = True
    hint_system: bool = True
    follow_up_questions: bool = False
    code_review: bool = True
    time_pressure: bool = False
    focus_areas: List[str] = ["technical", "problem-solving", "communication"]
    max_tokens: int = 1000
    timeout: int = 30
    custom_prompt: str = ""
    excluded_topics: List[str] = []
    
    # New question type configurations
    question_types: List[QuestionTypeConfig] = []
    behavioral_categories: List[str] = ["leadership", "teamwork", "problem-solving", "communication"]
    technical_categories: List[str] = ["algorithms", "data-structures", "system-design", "coding"]
    system_design_categories: List[str] = ["scalability", "architecture", "databases", "distributed-systems"]
    question_distribution: Dict[str, int] = {}


class InterviewSession:
    def __init__(self, session_id: str, candidate: CandidateProfile):
        self.session_id = session_id
        self.candidate = candidate
        self.orchestrator = OrchestratorAgent(
            agent_config, llm_client, interviewer, topic_manager, evaluator
        )
        self.current_question: Optional[Question] = None
        self.is_active = False


# API Endpoints

@app.get("/", response_class=HTMLResponse)
async def serve_frontend():
    """Serve the main frontend HTML page"""
    try:
        with open("static/index.html", "r", encoding="utf-8") as f:
            return HTMLResponse(f.read())
    except FileNotFoundError:
        return HTMLResponse("<h1>Frontend not found</h1><p>Please ensure static/index.html exists</p>", status_code=404)


@app.post("/api/interview/start")
async def start_interview(request: InterviewStartRequest, user_id: Optional[str] = "default"):
    """Start a new interview session"""
    try:
        # Generate session ID
        session_id = str(uuid.uuid4())
        
        # Get user settings
        settings_dict = user_settings.get(user_id, InterviewSettings().dict())
        settings = InterviewSettings(**settings_dict)
        
        # Create candidate profile
        candidate = CandidateProfile.from_resume_and_job(
            request.candidate.resume_text,
            request.candidate.job_description,
            request.candidate.name
        )
        
        # Create interview session with settings
        session = InterviewSession(session_id, candidate)
        session.settings = settings
        interview_sessions[session_id] = session
        
        # Use settings duration if not specified in request
        duration_minutes = request.duration_minutes or settings.duration
        
        # Start the interview with settings
        start_result = await session.orchestrator.process({
            "action": "start_interview",
            "candidate": candidate,
            "duration_minutes": duration_minutes,
            "settings": settings.dict()
        })
        
        session.is_active = True
        
        return {
            "success": True,
            "session_id": session_id,
            "candidate": {
                "name": candidate.name,
                "position": candidate.target_position,
                "experience": candidate.years_experience,
                "seniority": candidate.seniority_level,
                "skills": candidate.skills[:10]  # Limit for display
            },
            "session_info": {
                "id": start_result['session'].id,
                "topics_count": len(start_result['topic_plan'].topics),
                "current_topic": start_result['current_topic'].name if start_result.get('current_topic') else None,
                "settings_applied": settings.dict()
            }
        }
        
    except Exception as e:
        logger.error(f"Failed to start interview: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Failed to start interview: {str(e)}")


@app.get("/api/interview/{session_id}/question")
async def get_next_question(session_id: str):
    """Get the next question for the interview"""
    try:
        session = interview_sessions.get(session_id)
        if not session or not session.is_active:
            raise HTTPException(status_code=404, detail="Interview session not found or inactive")
        
        # Get next question
        question_result = await session.orchestrator.process({
            "action": "get_next_question",
            "candidate": session.candidate
        })
        
        question = question_result["question"]
        session.current_question = question
        
        return {
            "success": True,
            "question": {
                "id": question.id,
                "text": question.text,
                "type": question.type.value,
                "difficulty": question.difficulty.value,
                "expected_duration_minutes": question.expected_duration_minutes,
                "topic": question.topic
            },
            "context": {
                "current_topic": question_result["current_topic"],
                "topic_time_spent": question_result["topic_time_spent"],
                "topic_time_allocated": question_result["topic_time_allocated"]
            }
        }
        
    except Exception as e:
        logger.error(f"Failed to get question: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Failed to get question: {str(e)}")


@app.post("/api/interview/response")
async def submit_response(request: ResponseSubmissionRequest):
    """Submit a response to the current question"""
    try:
        session = interview_sessions.get(request.session_id)
        if not session or not session.is_active:
            raise HTTPException(status_code=404, detail="Interview session not found or inactive")
        
        if not session.current_question or session.current_question.id != request.question_id:
            raise HTTPException(status_code=400, detail="Invalid question ID")
        
        # Handle audio responses - convert to text or process directly
        response_text = request.response_text
        
        if request.response_type == "audio":
            if request.response_audio:
                # For now, create a text representation of the audio response
                # In a full implementation, this would use speech-to-text
                if request.audio_duration and request.audio_duration < 5:
                    # Very short audio - likely poor response
                    response_text = "I said in audio that I don't know how to solve this problem"
                elif request.audio_duration and request.audio_duration < 15:
                    response_text = "I provided a brief audio response but it was unclear and lacked technical detail"
                else:
                    response_text = request.response_text if request.response_text else "I provided an audio response to this question"
                
                logger.info(f"Processing audio response: {request.audio_format}, duration: {request.audio_duration}s")
            else:
                raise HTTPException(status_code=400, detail="Audio response type specified but no audio data provided")
        
        if not response_text:
            raise HTTPException(status_code=400, detail="No response text or audio provided")
        
        # Process the response (both text and audio responses go through same evaluation)
        response_result = await session.orchestrator.process({
            "action": "process_response",
            "response_text": response_text,
            "question_id": request.question_id,
            "candidate": session.candidate,
            "duration_seconds": request.duration_seconds,
            "response_type": request.response_type,
            "audio_duration": request.audio_duration
        })
        
        evaluation = response_result["evaluation"]
        
        return {
            "success": True,
            "evaluation": {
                # New comprehensive 5-criteria scores
                "clarity_of_thought_score": evaluation.clarity_of_thought_score,
                "depth_of_knowledge_score": evaluation.depth_of_knowledge_score,
                "problem_solving_approach_score": evaluation.problem_solving_approach_score,
                "communication_skills_score": evaluation.communication_skills_score,
                "accuracy_correctness_score": evaluation.accuracy_correctness_score,
                "overall_score": evaluation.overall_score,
                
                # Legacy compatibility scores (calculated from new scores)
                "technical_score": evaluation.technical_score,
                "communication_score": evaluation.communication_score,
                "completeness_score": evaluation.completeness_score,
                
                # Detailed sub-scores for full transparency
                "detailed_criteria": {
                    # Clarity of Thought sub-scores
                    "understanding_question": evaluation.detailed_criteria.understanding_question,
                    "logical_structure": evaluation.detailed_criteria.logical_structure,
                    "confirmation_clarity": evaluation.detailed_criteria.confirmation_clarity,
                    
                    # Depth of Knowledge sub-scores
                    "relevant_knowledge": evaluation.detailed_criteria.relevant_knowledge,
                    "trade_off_awareness": evaluation.detailed_criteria.trade_off_awareness,
                    "real_world_application": evaluation.detailed_criteria.real_world_application,
                    
                    # Problem-Solving Approach sub-scores
                    "problem_breakdown": evaluation.detailed_criteria.problem_breakdown,
                    "edge_case_consideration": evaluation.detailed_criteria.edge_case_consideration,
                    "efficiency_thinking": evaluation.detailed_criteria.efficiency_thinking,
                    
                    # Communication Skills sub-scores
                    "clear_concise_explanation": evaluation.detailed_criteria.clear_concise_explanation,
                    "use_of_examples": evaluation.detailed_criteria.use_of_examples,
                    "collaborative_approach": evaluation.detailed_criteria.collaborative_approach,
                    
                    # Accuracy & Correctness sub-scores
                    "factual_correctness": evaluation.detailed_criteria.factual_correctness,
                    "direct_relevance": evaluation.detailed_criteria.direct_relevance,
                    "appropriate_confidence": evaluation.detailed_criteria.appropriate_confidence
                },
                
                "feedback": evaluation.feedback,
                "strengths": evaluation.strengths,
                "areas_for_improvement": evaluation.areas_for_improvement,
                "evaluation_type": "llm_generated",  # Indicate this is real LLM evaluation
                "scoring_system": "ultra_strict_5_criteria"  # Indicate the scoring system used
            },
            "should_transition": response_result["should_transition"],
            "follow_up": response_result.get("follow_up"),
            "session_summary": response_result["session_summary"]
        }
        
    except Exception as e:
        logger.error(f"Failed to process response: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Failed to process response: {str(e)}")


@app.post("/api/interview/{session_id}/end")
async def end_interview(session_id: str):
    """End the interview and get final evaluation"""
    try:
        session = interview_sessions.get(session_id)
        if not session:
            raise HTTPException(status_code=404, detail="Interview session not found")
        
        # End the interview
        end_result = await session.orchestrator.process({
            "action": "end_interview",
            "candidate": session.candidate
        })
        
        session.is_active = False
        
        feedback = end_result["feedback_summary"]
        final_eval = end_result["final_evaluation"]["final_evaluation"]
        final_eval_scores = end_result["final_evaluation"]["average_scores"]
        metrics = end_result["metrics"]
        
        # Get step-by-step breakdown if available
        step_scores = final_eval_scores.get("step_scores", [])
        step_breakdown = []
        for step in step_scores:
            step_breakdown.append({
                "step": step["step"],
                "overall_score": step["overall_score"],
                "clarity_of_thought": step["clarity_of_thought"],
                "depth_of_knowledge": step["depth_of_knowledge"], 
                "problem_solving_approach": step["problem_solving_approach"],
                "communication_skills": step["communication_skills"],
                "accuracy_correctness": step["accuracy_correctness"],
                "weight": step["weight"]
            })
        
        return {
            "success": True,
            "final_evaluation": {
                "hire_recommendation": final_eval["hire_recommendation"],
                "confidence_level": final_eval["confidence_level"],
                "summary": final_eval["summary"],
                "key_decision_factors": final_eval.get("key_decision_factors", [])
            },
            "comprehensive_scores": {
                # Weighted average scores from all step evaluations
                "clarity_of_thought_score": final_eval_scores.get("clarity_of_thought", 0),
                "depth_of_knowledge_score": final_eval_scores.get("depth_of_knowledge", 0),
                "problem_solving_approach_score": final_eval_scores.get("problem_solving_approach", 0),
                "communication_skills_score": final_eval_scores.get("communication_skills", 0),
                "accuracy_correctness_score": final_eval_scores.get("accuracy_correctness", 0),
                "overall_weighted_average": final_eval_scores.get("overall", 0),
                
                # Legacy compatibility scores
                "technical_score": final_eval_scores.get("technical", 0),
                "communication_score": final_eval_scores.get("communication", 0),
                "completeness_score": final_eval_scores.get("completeness", 0)
            },
            "step_by_step_breakdown": step_breakdown,
            "feedback_summary": {
                "overall_performance": feedback["overall_performance"],
                "key_strengths": feedback["key_strengths"],
                "areas_to_improve": feedback["areas_to_improve"],
                "specific_recommendations": feedback["specific_recommendations"],
                "readiness_assessment": feedback.get("readiness_assessment", "Assessment not available")
            },
            "metrics": {
                "total_questions": metrics["total_questions"],
                "total_responses": len(end_result["session"].responses),
                "session_duration": metrics["session_duration"],
                "topics_covered": metrics["topics_covered"],
                "average_score": metrics["average_score"]
            },
            "evaluation_metadata": {
                "evaluation_type": "llm_generated_weighted_average",
                "scoring_system": "ultra_strict_5_criteria",
                "calculation_method": "weighted_average_of_step_evaluations"
            }
        }
        
    except Exception as e:
        logger.error(f"Failed to end interview: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Failed to end interview: {str(e)}")


@app.get("/settings", response_class=HTMLResponse)
async def serve_settings_page():
    """Serve the settings page"""
    try:
        with open("static/settings.html", "r", encoding="utf-8") as f:
            return HTMLResponse(f.read())
    except FileNotFoundError:
        return HTMLResponse("<h1>Settings page not found</h1><p>Please ensure static/settings.html exists</p>", status_code=404)


@app.get("/api/settings")
async def get_settings(user_id: Optional[str] = "default"):
    """Get current user settings"""
    settings = user_settings.get(user_id, InterviewSettings().dict())
    return {"success": True, "settings": settings}


@app.post("/api/settings/save")
async def save_settings(settings_data: dict, user_id: Optional[str] = "default"):
    """Save user settings"""
    try:
        settings = InterviewSettings(**settings_data)
        user_settings[user_id] = settings.dict()
        
        # Log the settings update
        logger.info(f"Settings updated for user {user_id}: {settings_data}")
        
        return {"success": True, "message": "Settings saved successfully"}
        
    except Exception as e:
        logger.error(f"Failed to save settings: {str(e)}")
        raise HTTPException(status_code=400, detail=f"Invalid settings data: {str(e)}")


@app.post("/api/extract-pdf-text")
async def extract_pdf_text(pdf_file: UploadFile = File(...)):
    """Extract text from uploaded PDF file"""
    try:
        if not pdf_file.filename.lower().endswith('.pdf'):
            raise HTTPException(status_code=400, detail="File must be a PDF")
        
        if pdf_file.size and pdf_file.size > 10 * 1024 * 1024:  # 10MB limit
            raise HTTPException(status_code=400, detail="File size must be less than 10MB")
        
        # Read PDF content
        content = await pdf_file.read()
        pdf_stream = io.BytesIO(content)
        
        # Extract text using PyPDF2
        pdf_reader = PyPDF2.PdfReader(pdf_stream)
        extracted_text = ""
        
        for page in pdf_reader.pages:
            try:
                page_text = page.extract_text()
                if page_text:
                    extracted_text += page_text + "\n"
            except Exception as page_error:
                logger.warning(f"Failed to extract text from page: {str(page_error)}")
                continue
        
        if not extracted_text.strip():
            raise HTTPException(status_code=400, detail="No text could be extracted from the PDF")
        
        logger.info(f"Successfully extracted {len(extracted_text)} characters from PDF: {pdf_file.filename}")
        
        return {
            "success": True,
            "text": extracted_text.strip(),
            "filename": pdf_file.filename,
            "character_count": len(extracted_text.strip())
        }
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to extract PDF text: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Failed to process PDF: {str(e)}")


@app.get("/api/health")
async def health_check():
    """Health check endpoint"""
    return {"status": "healthy", "sessions": len(interview_sessions), "users_with_settings": len(user_settings)}

'''
# Mount static files
try:
    app.mount("/static", StaticFiles(directory="static"), name="static")
except Exception:
    # Create static directory if it doesn't exist
    Path("static").mkdir(exist_ok=True)
    app.mount("/static", StaticFiles(directory="static"), name="static")'''


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("web_app:app", host="0.0.0.0", port=8000, reload=False)