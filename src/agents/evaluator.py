import json
from datetime import datetime
from typing import Dict, Any, List
from .base import BaseAgent, AgentConfig
from ..models.candidate import CandidateProfile
from ..models.session import Question, Response, Evaluation, EvaluationCriteria
from ..utils.llm_client import LLMClient

import logging
logger = logging.getLogger(__name__)

class EvaluatorAgent(BaseAgent):
    def __init__(self, config: AgentConfig, llm_client: LLMClient):
        super().__init__(config)
        self.llm_client = llm_client
        
    async def process(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        action = input_data.get("action")
        
        if action == "evaluate_response":
            return await self._evaluate_response(input_data)
        elif action == "generate_feedback":
            return await self._generate_feedback(input_data)
        elif action == "final_evaluation":
            return await self._generate_final_evaluation(input_data)
        else:
            raise ValueError(f"Unknown action: {action}")
    
    async def _evaluate_response(self, data: Dict[str, Any]) -> Dict[str, Any]:
        question: Question = data["question"]
        response: Response = data["response"]
        candidate: CandidateProfile = data["candidate"]
        settings = data.get("settings", {})
        
        logger.info(f"[EVALUATOR] Starting evaluation for response: {response.text[:100]}...")
        logger.info(f"[EVALUATOR] Question type: {question.type}, Topic: {question.topic}")
        logger.info(f"[EVALUATOR] Candidate: {candidate.name}, Position: {candidate.target_position}")
        
        prompt = self._build_evaluation_prompt(question, response, candidate, settings)
        logger.info(f"[EVALUATOR] Generated prompt length: {len(prompt)} characters")
        
        response_format = {
            # Detailed sub-scores for each criterion
            "detailed_criteria": {
                # Clarity of Thought sub-scores
                "understanding_question": "number",
                "logical_structure": "number", 
                "confirmation_clarity": "number",
                # Depth of Knowledge sub-scores
                "relevant_knowledge": "number",
                "trade_off_awareness": "number",
                "real_world_application": "number",
                # Problem-Solving Approach sub-scores
                "problem_breakdown": "number",
                "edge_case_consideration": "number", 
                "efficiency_thinking": "number",
                # Communication Skills sub-scores
                "clear_concise_explanation": "number",
                "use_of_examples": "number",
                "collaborative_approach": "number",
                # Accuracy & Correctness sub-scores
                "factual_correctness": "number",
                "direct_relevance": "number",
                "appropriate_confidence": "number"
            },
            # Main criterion scores (calculated from sub-scores)
            "clarity_of_thought_score": "number",
            "depth_of_knowledge_score": "number", 
            "problem_solving_approach_score": "number",
            "communication_skills_score": "number",
            "accuracy_correctness_score": "number",
            "overall_score": "number",
            "feedback": "string",
            "strengths": ["string"],
            "areas_for_improvement": ["string"],
            "reasoning": "string"
        }
        
        # Use settings temperature if available
        temperature = settings.get("creativity", self.config.temperature) if settings else self.config.temperature
        
        logger.info(f"[EVALUATOR] Calling LLM with temperature: {temperature}")
        
        result = await self.execute_with_retry(
            self.llm_client.generate_structured_response,
            [{"role": "user", "content": prompt}],
            response_format,
            temperature=temperature
        )
        
        logger.info(f"[EVALUATOR] LLM response received: {result.get('overall_score', 'N/A')} overall score")
        logger.info(f"[EVALUATOR] Feedback preview: {result.get('feedback', 'N/A')[:100]}...")
        
        # Create detailed criteria object
        detailed_criteria = EvaluationCriteria(**result["detailed_criteria"])
        
        evaluation = Evaluation(
            response_id=response.id,
            clarity_of_thought_score=result["clarity_of_thought_score"],
            depth_of_knowledge_score=result["depth_of_knowledge_score"],
            problem_solving_approach_score=result["problem_solving_approach_score"],
            communication_skills_score=result["communication_skills_score"],
            accuracy_correctness_score=result["accuracy_correctness_score"],
            overall_score=result["overall_score"],
            detailed_criteria=detailed_criteria,
            feedback=result["feedback"],
            strengths=result["strengths"],
            areas_for_improvement=result["areas_for_improvement"]
        )
        
        return {
            "evaluation": evaluation,
            "reasoning": result["reasoning"]
        }
    
    async def _generate_feedback(self, data: Dict[str, Any]) -> Dict[str, Any]:
        evaluations: List[Evaluation] = data["evaluations"]
        candidate: CandidateProfile = data["candidate"]
        questions: List[Question] = data.get("questions", [])
        
        prompt = self._build_feedback_prompt(evaluations, candidate, questions)
        
        response_format = {
            "overall_performance": "string",
            "key_strengths": ["string"],
            "areas_to_improve": ["string"],
            "specific_recommendations": ["string"],
            "readiness_assessment": "string"
        }
        
        result = await self.execute_with_retry(
            self.llm_client.generate_structured_response,
            [{"role": "user", "content": prompt}],
            response_format,
            temperature=self.config.temperature
        )
        
        return {
            "feedback_summary": result,
            "average_scores": self._calculate_average_scores(evaluations)
        }
    
    async def _generate_final_evaluation(self, data: Dict[str, Any]) -> Dict[str, Any]:
        evaluations: List[Evaluation] = data["evaluations"]
        candidate: CandidateProfile = data["candidate"]
        session_duration_minutes: float = data.get("session_duration", 0)
        
        avg_scores = self._calculate_average_scores(evaluations)
        
        prompt = self._build_final_evaluation_prompt(evaluations, candidate, avg_scores, session_duration_minutes)
        
        response_format = {
            "hire_recommendation": "strong_hire|hire|no_hire|strong_no_hire",
            "confidence_level": "number",
            "summary": "string",
            "key_decision_factors": ["string"],
            "interview_quality_score": "number"
        }
        
        result = await self.execute_with_retry(
            self.llm_client.generate_structured_response,
            [{"role": "user", "content": prompt}],
            response_format,
            temperature=0.3  # Lower temperature for final decision
        )
        
        return {
            "final_evaluation": result,
            "average_scores": avg_scores,
            "total_responses": len(evaluations)
        }
    
    def _calculate_average_scores(self, evaluations: List[Evaluation]) -> Dict[str, float]:
        if not evaluations:
            return {
                # Legacy compatibility
                "technical": 0, "communication": 0, "completeness": 0, "overall": 0,
                # New comprehensive criteria
                "clarity_of_thought": 0, "depth_of_knowledge": 0, "problem_solving_approach": 0,
                "communication_skills": 0, "accuracy_correctness": 0,
                # Individual step scores for tracking
                "step_scores": []
            }
        
        # Calculate weighted averages - each evaluation can have different importance
        total_weight = len(evaluations)  # Simple equal weighting for now
        
        # Store individual step scores for reporting
        step_scores = []
        for i, eval in enumerate(evaluations):
            step_scores.append({
                "step": i + 1,
                "overall_score": eval.overall_score,
                "clarity_of_thought": eval.clarity_of_thought_score,
                "depth_of_knowledge": eval.depth_of_knowledge_score, 
                "problem_solving_approach": eval.problem_solving_approach_score,
                "communication_skills": eval.communication_skills_score,
                "accuracy_correctness": eval.accuracy_correctness_score,
                "weight": 1.0  # Equal weight for now, could be adjusted based on question difficulty/importance
            })
        
        # Calculate weighted averages for both legacy and new scoring systems
        avg_scores = {
            # Legacy compatibility (uses property methods) - weighted average of step evaluations
            "technical": sum(e.technical_score for e in evaluations) / len(evaluations),
            "communication": sum(e.communication_score for e in evaluations) / len(evaluations),
            "completeness": sum(e.completeness_score for e in evaluations) / len(evaluations),
            
            # New comprehensive criteria - weighted average of step evaluations
            "clarity_of_thought": sum(e.clarity_of_thought_score for e in evaluations) / len(evaluations),
            "depth_of_knowledge": sum(e.depth_of_knowledge_score for e in evaluations) / len(evaluations),
            "problem_solving_approach": sum(e.problem_solving_approach_score for e in evaluations) / len(evaluations),
            "communication_skills": sum(e.communication_skills_score for e in evaluations) / len(evaluations),
            "accuracy_correctness": sum(e.accuracy_correctness_score for e in evaluations) / len(evaluations),
            
            # Individual step scores for detailed reporting
            "step_scores": step_scores
        }
        
        # Overall score is weighted average of all individual step overall scores
        avg_scores["overall"] = sum(e.overall_score for e in evaluations) / len(evaluations)
        
        return avg_scores
    
    def _build_evaluation_prompt(self, question: Question, response: Response, candidate: CandidateProfile, settings: Dict[str, Any] = None) -> str:
        # Build settings-specific evaluation criteria
        evaluation_focus = self._build_evaluation_focus(settings, question.type.value)
        
        settings_context = ""
        if settings:
            interview_type = settings.get("interviewType", "technical")
            focus_areas = settings.get("focusAreas", [])
            detailed_feedback = settings.get("detailedFeedback", True)
            code_review = settings.get("codeReview", False)
            
            settings_context = f"""
INTERVIEW SETTINGS:
- Interview Type: {interview_type}
- Focus Areas: {', '.join(focus_areas)}
- Detailed Feedback: {'Enabled' if detailed_feedback else 'Basic'}
- Code Review: {'Enabled' if code_review else 'Disabled'}
"""

        return f"""
You are evaluating a candidate's response in a mock interview with STRICT, REALISTIC scoring standards.

CRITICAL: You must be very harsh and critical. Most responses should score 3-7, only exceptional ones reach 8-10.

EVALUATION SESSION INFO:
- Response ID: {response.id}
- Question ID: {question.id}
- Evaluation Timestamp: {datetime.now().isoformat()}

CANDIDATE CONTEXT:
- Name: {candidate.name}
- Position: {candidate.target_position}
- Experience: {candidate.years_experience} years
- Seniority: {candidate.seniority_level}
- Key Skills: {', '.join(candidate.skills[:5])}

{settings_context}

QUESTION ASKED:
Type: {question.type}
Topic: {question.topic}  
Difficulty: {question.difficulty}
Question: {question.text}

CANDIDATE RESPONSE:
{response.text}

RESPONSE TIME: {response.duration_seconds} seconds
RESPONSE TIMESTAMP: {response.created_at.isoformat()}

MANDATORY RESPONSE ANALYSIS - APPLY THESE HARSH PENALTIES IMMEDIATELY:

AUTOMATIC FAILURE CONDITIONS (Apply MAX 2.0 to ALL criteria):
- Contains "I don't know", "I'm not sure", "I can't", "sorry I don't know"
- Response is <30 words total
- No technical content whatsoever
- Admits complete ignorance

SEVERE PENALTY CONDITIONS (Apply MAX 3.0 to affected criteria):
- Contains "sorry", "not sure", "don't really know" → MAX 3.0 to ALL criteria  
- Very short response (30-50 words) → MAX 3.0 to ALL criteria
- Off-topic or completely misunderstands question → MAX 2.0 to clarity_of_thought
- Zero problem-solving attempt shown → MAX 2.0 to problem_solving_approach
- Contains major factual errors → MAX 2.0 to accuracy_correctness

MODERATE PENALTY CONDITIONS (Apply MAX 4.0 to affected criteria):
- Vague/generic without specifics → MAX 4.0 to depth_of_knowledge
- Rambling/unclear structure → MAX 4.0 to communication_skills  
- Shows uncertainty about basics → MAX 4.0 to relevant areas

CRITICAL: If response shows ANY of the automatic failure conditions, NO sub-criterion can score above 2.0. 
If response shows 2+ severe penalty conditions, NO sub-criterion can score above 3.0.

{evaluation_focus}

STRICT SCORING ENFORCEMENT:
- Consider the candidate's seniority level (expect MORE from senior candidates - be harsher)
- Weight scores according to the interview focus areas
- Technical accuracy is CRUCIAL - penalize heavily for errors or vagueness
- Communication clarity must be exceptional to score high
- Partial credit only for truly solid approaches, not weak attempts
- Be CRITICAL and DISCERNING - this affects hiring decisions
- For behavioral questions, require clear STAR method structure for high scores
- For coding questions, require optimal algorithmic thinking for scores >7

MANDATORY CALCULATION STEPS - FOLLOW EXACTLY:

STEP 1: Apply penalty caps from response analysis above (REQUIRED - DO NOT SKIP)
STEP 2: Score each sub-criterion using these HARSH standards:
   - 0-1: Complete failure/no attempt/wrong
   - 2-3: Poor with major problems  
   - 4-5: Below average, significant gaps
   - 6-7: Average performance (this should be RARE)
   - 8-10: Exceptional (almost never give these scores)

STEP 3: Calculate main criterion scores = average of 3 sub-criteria (AFTER penalty caps applied)

STEP 4: Apply these MANDATORY penalty multipliers to overall score:
   - If ANY criterion < 2.5: multiply overall × 0.6
   - If ANY criterion < 3.0: multiply overall × 0.7
   - If 2+ criteria < 4.0: multiply overall × 0.8
   - If 3+ criteria < 5.0: multiply overall × 0.9

REALITY CHECK: 
- "I don't know" responses should get 0.5-1.5 overall
- Short/vague responses should get 1.0-3.0 overall  
- Average responses should get 3.0-5.0 overall
- Good responses should get 5.0-7.0 overall

If your overall score is above 6.0, re-examine - you're probably being too lenient!
"""
    
    def _build_evaluation_focus(self, settings: Dict[str, Any], question_type: str) -> str:
        """Build comprehensive evaluation criteria based on the 5-criteria rubric"""
        focus_areas = settings.get("focusAreas", []) if settings else []
        detailed_feedback = settings.get("detailedFeedback", True) if settings else True
        code_review = settings.get("codeReview", False) if settings else False
        
        criteria = ["""
ULTRA-STRICT EVALUATION RUBRIC - BE ABSOLUTELY RUTHLESS:

You are a HARSH evaluator. Most responses should score 1-4, with only truly exceptional responses reaching 6+.
DO NOT BE KIND OR GENEROUS. This is a rigorous technical evaluation.

AUTOMATIC SCORING CAPS - APPLY IMMEDIATELY:
- "I don't know" or admissions of ignorance → MAX 2.0 for ALL criteria
- Response <30 words → MAX 2.0 for ALL criteria
- Contains "sorry", "not sure", "can't" → MAX 3.0 for ALL criteria
- No technical content → MAX 2.0 for ALL criteria
- Off-topic response → MAX 2.0 for clarity_of_thought
- Zero problem-solving shown → MAX 2.0 for problem_solving_approach
- Major factual errors → MAX 2.0 for accuracy_correctness

ULTRA-HARSH SCORING SCALE:
0-1: Complete failure, no competency shown
2-3: Poor performance, major deficiencies
4-5: Below average, significant improvement needed
6-7: Average competency (VERY RARE to achieve)
8-10: Exceptional performance (almost NEVER give these scores)

1. CLARITY OF THOUGHT (Score 0-10)
   Sub-criteria to evaluate with STRICT thresholds:
   - understanding_question (0-10): 
     * 0-2: Completely misunderstood or ignored the question
     * 3-4: Major misunderstanding, answered different question
     * 5-6: Partial understanding, missed key aspects
     * 7-8: Good understanding with minor gaps
     * 9-10: Perfect understanding, restated question accurately
   
   - logical_structure (0-10):
     * 0-2: No structure, completely scattered thoughts
     * 3-4: Poor structure, hard to follow reasoning
     * 5-6: Basic structure but some logical jumps
     * 7-8: Clear logical flow with minor gaps
     * 9-10: Excellent step-by-step logical progression
   
   - confirmation_clarity (0-10):
     * 0-2: Never engaged with clarification
     * 3-4: Minimal engagement, assumptions made
     * 5-6: Some clarification but missed key points
     * 7-8: Good clarification and confirmation
     * 9-10: Excellent collaborative clarification

2. DEPTH OF KNOWLEDGE (Score 0-10)
   - relevant_knowledge (0-10):
     * 0-2: No relevant knowledge demonstrated
     * 3-4: Minimal knowledge, mostly surface-level
     * 5-6: Basic knowledge but lacks depth
     * 7-8: Solid knowledge with good understanding
     * 9-10: Deep expertise clearly demonstrated
   
   - trade_off_awareness (0-10):
     * 0-2: No awareness of alternatives or trade-offs
     * 3-4: Minimal awareness, one-dimensional thinking
     * 5-6: Some awareness but limited analysis
     * 7-8: Good trade-off analysis and alternatives
     * 9-10: Excellent nuanced trade-off discussion
   
   - real_world_application (0-10):
     * 0-2: No practical context or examples
     * 3-4: Minimal practical relevance
     * 5-6: Some practical examples but basic
     * 7-8: Good real-world connections
     * 9-10: Excellent practical insights and examples

3. PROBLEM-SOLVING APPROACH (Score 0-10)
   - problem_breakdown (0-10):
     * 0-2: No systematic approach, attacked randomly
     * 3-4: Minimal breakdown, mostly ad-hoc
     * 5-6: Basic breakdown but missing key components
     * 7-8: Good systematic breakdown
     * 9-10: Excellent methodical decomposition
   
   - edge_case_consideration (0-10):
     * 0-2: No consideration of edge cases or exceptions
     * 3-4: Minimal awareness of potential issues
     * 5-6: Some edge cases mentioned but superficial
     * 7-8: Good edge case analysis
     * 9-10: Comprehensive edge case consideration
   
   - efficiency_thinking (0-10):
     * 0-2: No consideration of efficiency/scalability
     * 3-4: Minimal efficiency awareness
     * 5-6: Basic efficiency considerations
     * 7-8: Good efficiency and scalability thinking
     * 9-10: Excellent optimization mindset

4. COMMUNICATION SKILLS (Score 0-10)
   - clear_concise_explanation (0-10):
     * 0-2: Completely unclear, rambling, or incoherent
     * 3-4: Poor clarity, hard to follow
     * 5-6: Adequate clarity but wordy or imprecise
     * 7-8: Clear and well-structured explanation
     * 9-10: Exceptionally clear and concise
   
   - use_of_examples (0-10):
     * 0-2: No examples or completely irrelevant ones
     * 3-4: Poor examples that don't clarify
     * 5-6: Basic examples with limited value
     * 7-8: Good relevant examples that help understanding
     * 9-10: Excellent examples that perfectly illustrate concepts
   
   - collaborative_approach (0-10):
     * 0-2: Pure monologue, no engagement
     * 3-4: Minimal interaction or engagement
     * 5-6: Some interaction but mostly one-sided
     * 7-8: Good collaborative engagement
     * 9-10: Excellent two-way collaborative discussion

5. ACCURACY & CORRECTNESS (Score 0-10)
   - factual_correctness (0-10):
     * 0-2: Major factual errors throughout
     * 3-4: Several significant errors
     * 5-6: Some minor errors but mostly correct
     * 7-8: Accurate with minimal errors
     * 9-10: Completely accurate and precise
   
   - direct_relevance (0-10):
     * 0-2: Completely off-topic or irrelevant
     * 3-4: Partially relevant but significant drift
     * 5-6: Mostly relevant but some tangents
     * 7-8: Directly relevant and focused
     * 9-10: Perfectly targeted and relevant
   
   - appropriate_confidence (0-10):
     * 0-2: Completely overconfident or wrong confidence level
     * 3-4: Poor confidence calibration
     * 5-6: Reasonable confidence but some miscalibration
     * 7-8: Well-calibrated confidence
     * 9-10: Perfect confidence calibration and humility

CALCULATION RULES WITH PENALTIES:
1. Apply response quality penalties first (caps maximum possible scores)
2. Calculate each sub-criterion score using strict thresholds above
3. Main criterion score = average of 3 sub-criteria (after penalties applied)
4. Overall score = weighted average with additional penalty multipliers:
   - If any criterion scores below 3.0: multiply overall by 0.8
   - If 2+ criteria score below 4.0: multiply overall by 0.7
   - If 3+ criteria score below 5.0: multiply overall by 0.6
"""]
        
        # Adjust weights based on focus areas and question type
        if focus_areas:
            criteria.append("\nFOCUS AREA WEIGHTING:")
            if "technical" in focus_areas:
                criteria.append("- HEAVILY WEIGHT: Depth of Knowledge, Problem-Solving Approach, Accuracy & Correctness")
            if "communication" in focus_areas:
                criteria.append("- HEAVILY WEIGHT: Communication Skills, Clarity of Thought")
            if "problem-solving" in focus_areas:
                criteria.append("- HEAVILY WEIGHT: Problem-Solving Approach, Clarity of Thought")
        
        # Question-type specific guidance
        if question_type == "behavioral":
            criteria.append("""
BEHAVIORAL QUESTION SPECIFIC GUIDANCE:
- For Clarity of Thought: Look for STAR method structure (Situation, Task, Action, Result)
- For Depth of Knowledge: Assess understanding of soft skills, leadership principles, team dynamics
- For Problem-Solving: Evaluate how they approached interpersonal or project challenges
- For Communication: Focus heavily on storytelling ability and emotional intelligence
- For Accuracy: Verify the believability and consistency of their examples""")
            
        elif question_type == "coding":
            if code_review:
                criteria.append("""
CODING QUESTION WITH CODE REVIEW:
- For Depth of Knowledge: Assess algorithmic knowledge, data structures, language proficiency
- For Problem-Solving: Evaluate algorithmic thinking, optimization approach, code structure
- For Accuracy: Check code correctness, syntax, edge case handling
- Additional: Code quality, readability, best practices, testing considerations""")
            else:
                criteria.append("""
CODING QUESTION GUIDANCE:
- For Depth of Knowledge: Focus on algorithmic and technical knowledge
- For Problem-Solving: Evaluate approach to breaking down the coding problem
- For Accuracy: Verify logical correctness of proposed solution""")
                
        elif question_type == "system_design":
            criteria.append("""
SYSTEM DESIGN QUESTION GUIDANCE:
- For Depth of Knowledge: Assess understanding of distributed systems, databases, scalability
- For Problem-Solving: Evaluate architectural thinking, component design, bottleneck identification
- For Communication: Focus on ability to explain complex systems clearly
- For Accuracy: Verify feasibility and correctness of proposed architecture""")
        
        if detailed_feedback:
            criteria.append("""
DETAILED FEEDBACK REQUIREMENTS:
- Provide specific examples from their response for each criterion
- Give concrete, actionable suggestions for improvement
- Highlight both strengths and areas for growth with specific context
- Reference specific parts of their answer in your evaluation""")
        
        return "\n".join(criteria)
    
    def _default_evaluation_criteria(self) -> str:
        return """
EVALUATION CRITERIA:
1. Technical Score (0-10): Accuracy, depth of knowledge, technical correctness
2. Communication Score (0-10): Clarity, structure, ability to explain concepts
3. Completeness Score (0-10): How thoroughly they addressed the question
4. Overall Score (0-10): Holistic assessment considering experience level
"""
    
    def _build_feedback_prompt(self, evaluations: List[Evaluation], candidate: CandidateProfile, questions: List[Question]) -> str:
        avg_scores = self._calculate_average_scores(evaluations)
        topics_covered = list(set(q.topic for q in questions))
        
        evaluation_summary = []
        for i, eval in enumerate(evaluations):
            evaluation_summary.append(f"Q{i+1}: Overall {eval.overall_score}/10 - {eval.feedback[:100]}...")
        
        # Generate step-by-step evaluation summary
        step_evaluation_summary = []
        step_scores = avg_scores.get('step_scores', [])
        for step in step_scores:
            step_evaluation_summary.append(
                f"Step {step['step']}: Overall {step['overall_score']:.1f}/10 "
                f"[Clarity: {step['clarity_of_thought']:.1f}, Knowledge: {step['depth_of_knowledge']:.1f}, "
                f"Problem-solving: {step['problem_solving_approach']:.1f}, Communication: {step['communication_skills']:.1f}, "
                f"Accuracy: {step['accuracy_correctness']:.1f}] (Weight: {step['weight']:.1f})"
            )
        
        return f"""
Generate comprehensive interview feedback based on STRICT evaluation scores using the 5-criteria system.

IMPORTANT: These scores were generated using harsh, realistic standards where:
- 0-2: Completely inadequate
- 3-4: Poor performance with major gaps  
- 5-6: Average/basic competency
- 7-8: Good performance meeting expectations
- 9-10: Exceptional performance

CANDIDATE: {candidate.name}
POSITION: {candidate.target_position}
EXPERIENCE: {candidate.years_experience} years

TOPICS COVERED: {', '.join(topics_covered)}

STEP-BY-STEP EVALUATION BREAKDOWN:
{chr(10).join(step_evaluation_summary)}

WEIGHTED AVERAGE SCORES (Final Comprehensive Assessment):
1. Clarity of Thought: {avg_scores.get('clarity_of_thought', 0):.2f}/10
2. Depth of Knowledge: {avg_scores.get('depth_of_knowledge', 0):.2f}/10
3. Problem-Solving Approach: {avg_scores.get('problem_solving_approach', 0):.2f}/10
4. Communication Skills: {avg_scores.get('communication_skills', 0):.2f}/10
5. Accuracy & Correctness: {avg_scores.get('accuracy_correctness', 0):.2f}/10
FINAL OVERALL SCORE: {avg_scores['overall']:.2f}/10 (Weighted Average of {len(evaluations)} step evaluations)

PERFORMANCE INTERPRETATION:
- Scores 6.0+: Above average performance for this role
- Scores 4.0-5.9: Below expectations, significant improvement needed
- Scores <4.0: Major concerns, substantial gaps in competency

LEGACY SCORES (for compatibility):
- Technical: {avg_scores['technical']:.2f}/10
- Communication: {avg_scores['communication']:.2f}/10  
- Completeness: {avg_scores['completeness']:.2f}/10

CALCULATION NOTE: Final scores are weighted averages of individual step evaluations. 
Each response was evaluated with ultra-strict standards and penalty multipliers applied.

Provide realistic, honest feedback that addresses:
1. Overall performance assessment - be frank about their current level
2. Key strengths demonstrated (if any) across all evaluation steps - don't inflate minor positives
3. Critical areas needing substantial improvement - be specific about gaps shown in multiple steps
4. Concrete, actionable recommendations with priority levels based on step-by-step analysis
5. Honest assessment of readiness for this role - don't sugarcoat based on consistent performance patterns

Context for feedback generation:
- Low scores (3-5) indicate fundamental gaps that need addressing
- Average scores (5-7) suggest basic competency but room for growth  
- High scores (7+) represent genuine strengths worth highlighting
- Consistency across steps matters - single good/bad responses don't define overall capability

Focus on the 5-criteria framework and provide specific examples from the step evaluations.
"""
    
    def _build_final_evaluation_prompt(self, evaluations: List[Evaluation], candidate: CandidateProfile, avg_scores: Dict[str, float], session_duration: float) -> str:
        # Generate detailed step-by-step breakdown for final evaluation
        step_breakdown = []
        step_scores = avg_scores.get('step_scores', [])
        for step in step_scores:
            step_breakdown.append(
                f"Step {step['step']}: {step['overall_score']:.2f}/10 "
                f"(C:{step['clarity_of_thought']:.1f}, K:{step['depth_of_knowledge']:.1f}, "
                f"P:{step['problem_solving_approach']:.1f}, Com:{step['communication_skills']:.1f}, "
                f"A:{step['accuracy_correctness']:.1f}) Weight: {step['weight']:.1f}"
            )
        
        return f"""
Make a final hiring recommendation based on WEIGHTED AVERAGE of STRICT step evaluations.

CRITICAL: Final scores are weighted averages of individual step evaluations, each using ultra-harsh standards.

CANDIDATE: {candidate.name}
POSITION: {candidate.target_position}
SENIORITY: {candidate.seniority_level}
SESSION DURATION: {session_duration:.1f} minutes

STEP-BY-STEP EVALUATION BREAKDOWN:
{chr(10).join(step_breakdown)}

FINAL WEIGHTED AVERAGE SCORES (from {len(evaluations)} step evaluations):
1. Clarity of Thought: {avg_scores.get('clarity_of_thought', 0):.2f}/10
2. Depth of Knowledge: {avg_scores.get('depth_of_knowledge', 0):.2f}/10
3. Problem-Solving Approach: {avg_scores.get('problem_solving_approach', 0):.2f}/10
4. Communication Skills: {avg_scores.get('communication_skills', 0):.2f}/10
5. Accuracy & Correctness: {avg_scores.get('accuracy_correctness', 0):.2f}/10

FINAL OVERALL SCORE: {avg_scores['overall']:.2f}/10 
(Calculated as weighted average of step overall scores: {[f"{score['overall_score']:.2f}" for score in step_scores]})

STRICT SCORE INTERPRETATION:
- 8.0+: Exceptional candidate, rare to achieve
- 6.5-7.9: Strong candidate, clearly above average
- 5.0-6.4: Average candidate, meets basic requirements
- 3.5-4.9: Below average, significant concerns
- <3.5: Major red flags, likely not suitable

LEGACY SCORES (calculated from step averages):
- Technical: {avg_scores['technical']:.2f}/10
- Communication: {avg_scores['communication']:.2f}/10
- Completeness: {avg_scores['completeness']:.2f}/10

REALISTIC RECOMMENDATION THRESHOLDS:
- Strong Hire: >7.5 overall, consistent strong performance across steps (very rare)
- Hire: 6.0-7.5 overall, solid competency shown across multiple evaluations
- No Hire: 3.5-6.0 overall, significant gaps affecting job performance
- Strong No Hire: <3.5 overall, fundamental issues across multiple evaluation steps

DECISION FACTORS - Analyze Step Consistency:
- Clarity of Thought: Consistent understanding across different questions/scenarios?
- Depth of Knowledge: Demonstrated real expertise across multiple topics?
- Problem-Solving Approach: Systematic problem-solving shown repeatedly?
- Communication Skills: Clear explanations maintained throughout interview?
- Accuracy & Correctness: Consistently accurate and precise responses?

Role-Specific Considerations for {candidate.target_position}:
- {candidate.seniority_level} level expectations should be appropriately high
- Experience level: {candidate.years_experience} years should match consistent performance
- Growth potential vs. patterns of capability gaps across steps
- Team fit based on communication consistency

CALCULATION VERIFICATION: 
Final score {avg_scores['overall']:.2f}/10 = Average of [{', '.join([f"{score['overall_score']:.2f}" for score in step_scores])}]
Each step used ultra-strict scoring with automatic penalty caps and multipliers.

IMPORTANT: Don't inflate recommendations. Weighted averages below 6.0 indicate consistent performance issues.
Be honest about patterns across evaluation steps. Consistent low performance = not ready for role.

Provide your recommendation with confidence level (0-1) and detailed reasoning based on step-by-step consistency analysis.
"""