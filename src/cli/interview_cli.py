import asyncio
import click
import time
from pathlib import Path
from typing import Optional
from colorama import init, Fore, Style
from ..models.candidate import CandidateProfile
from ..models.session import Question, Response
from ..agents.base import AgentConfig
from ..agents.interviewer import InterviewerAgent
from ..agents.topic_manager import TopicManagerAgent
from ..agents.evaluator import EvaluatorAgent
from ..agents.orchestrator import OrchestratorAgent
from ..utils.llm_client import LLMClient
from ..utils.logger import setup_logger
from ..utils.config import load_config

init(autoreset=True)


class InterviewCLI:
    def __init__(self):
        self.config = load_config()
        self.logger = setup_logger(level=self.config["log_level"])
        
        self.llm_client = LLMClient(
            api_key=self.config["openai_api_key"],
            model=self.config["model"]
        )
        
        agent_config = AgentConfig(
            name="interview_system",
            model=self.config["model"],
            temperature=self.config["temperature"],
            max_tokens=self.config["max_tokens"],
            timeout_seconds=self.config["timeout"],
            max_retries=self.config["max_retries"]
        )
        
        self.interviewer = InterviewerAgent(agent_config, self.llm_client)
        self.topic_manager = TopicManagerAgent(agent_config, self.llm_client)
        self.evaluator = EvaluatorAgent(agent_config, self.llm_client)
        self.orchestrator = OrchestratorAgent(
            agent_config, self.llm_client, self.interviewer, self.topic_manager, self.evaluator
        )
        
        self.candidate: Optional[CandidateProfile] = None
        self.current_question: Optional[Question] = None
        
    async def start_interview(self, resume_path: str, job_description_path: str, candidate_name: str = "Candidate"):
        """Start a new interview session"""
        try:
            print(f"\n{Fore.CYAN}🎯 AI Mock Interview Coach{Style.RESET_ALL}")
            print(f"{Fore.YELLOW}Loading candidate profile...{Style.RESET_ALL}")
            
            resume_text = Path(resume_path).read_text()
            job_description = Path(job_description_path).read_text()
            
            self.candidate = CandidateProfile.from_resume_and_job(
                resume_text, job_description, candidate_name
            )
            
            print(f"\n{Fore.GREEN}✅ Profile loaded:{Style.RESET_ALL}")
            print(f"   Name: {self.candidate.name}")
            print(f"   Position: {self.candidate.target_position}")
            print(f"   Experience: {self.candidate.years_experience} years")
            print(f"   Seniority: {self.candidate.seniority_level}")
            
            print(f"\n{Fore.YELLOW}Initializing interview session...{Style.RESET_ALL}")
            
            start_result = await self.orchestrator.process({
                "action": "start_interview",
                "candidate": self.candidate,
                "duration_minutes": 45
            })
            
            print(f"\n{Fore.GREEN}🚀 Interview Started!{Style.RESET_ALL}")
            print(f"   Session ID: {start_result['session'].id}")
            print(f"   Topics planned: {len(start_result['topic_plan'].topics)}")
            print(f"   Current topic: {Fore.BLUE}{start_result['current_topic'].name}{Style.RESET_ALL}")
            
            await self._interview_loop()
            
        except Exception as e:
            self.logger.error(f"Failed to start interview: {str(e)}")
            print(f"\n{Fore.RED}❌ Error: {str(e)}{Style.RESET_ALL}")
    
    async def _interview_loop(self):
        """Main interview interaction loop"""
        question_count = 0
        
        while True:
            try:
                # Get next question
                print(f"\n{Fore.YELLOW}Generating question...{Style.RESET_ALL}")
                
                question_result = await self.orchestrator.process({
                    "action": "get_next_question",
                    "candidate": self.candidate
                })
                
                self.current_question = question_result["question"]
                question_count += 1
                
                # Display question with context
                self._display_question(question_result, question_count)
                
                # Get user response
                response_text = self._get_user_response()
                
                if response_text.lower() in ['quit', 'exit', 'end']:
                    break
                
                # Process response
                print(f"\n{Fore.YELLOW}Evaluating response...{Style.RESET_ALL}")
                
                start_time = time.time()
                response_result = await self.orchestrator.process({
                    "action": "process_response",
                    "response_text": response_text,
                    "question_id": self.current_question.id,
                    "candidate": self.candidate,
                    "duration_seconds": int(time.time() - start_time)
                })
                
                # Display evaluation and feedback
                self._display_evaluation(response_result)
                
                # Check for topic transition
                if response_result["should_transition"]:
                    if self.orchestrator.current_topic:
                        print(f"\n{Fore.BLUE}📋 Moving to next topic: {self.orchestrator.current_topic.name}{Style.RESET_ALL}")
                    else:
                        print(f"\n{Fore.BLUE}📋 All topics completed!{Style.RESET_ALL}")
                        break
                
                # Ask follow-up question if suggested
                if response_result.get("follow_up") and response_result["follow_up"]["should_ask"]:
                    await self._handle_follow_up(response_result["follow_up"])
                
                # Continue or end check
                if not self._should_continue():
                    break
                    
            except KeyboardInterrupt:
                print(f"\n{Fore.YELLOW}Interview interrupted by user{Style.RESET_ALL}")
                break
            except Exception as e:
                self.logger.error(f"Interview loop error: {str(e)}")
                print(f"\n{Fore.RED}❌ Error: {str(e)}{Style.RESET_ALL}")
                continue
        
        await self._end_interview()
    
    async def _handle_follow_up(self, follow_up_data):
        """Handle follow-up questions"""
        follow_up_question = follow_up_data["follow_up_question"]
        
        print(f"\n{Fore.MAGENTA}💬 Follow-up Question:{Style.RESET_ALL}")
        print(f"   {follow_up_question.text}")
        
        response_text = self._get_user_response()
        
        if response_text.lower() not in ['quit', 'exit', 'end', 'skip']:
            # Process follow-up response
            await self.orchestrator.process({
                "action": "process_response", 
                "response_text": response_text,
                "question_id": follow_up_question.id,
                "candidate": self.candidate,
                "duration_seconds": 60
            })
    
    async def _end_interview(self):
        """End the interview and provide final evaluation"""
        print(f"\n{Fore.CYAN}Generating final evaluation...{Style.RESET_ALL}")
        
        try:
            end_result = await self.orchestrator.process({
                "action": "end_interview",
                "candidate": self.candidate
            })
            
            self._display_final_results(end_result)
            
        except Exception as e:
            self.logger.error(f"Failed to end interview: {str(e)}")
            print(f"\n{Fore.RED}❌ Error generating final evaluation: {str(e)}{Style.RESET_ALL}")
    
    def _display_question(self, question_result, question_number):
        """Display the current question with context"""
        question = question_result["question"]
        current_topic = question_result["current_topic"]
        time_spent = question_result["topic_time_spent"]
        time_allocated = question_result["topic_time_allocated"]
        
        print(f"\n{Fore.BLUE}{'='*60}{Style.RESET_ALL}")
        print(f"{Fore.WHITE}Question #{question_number}{Style.RESET_ALL}")
        print(f"{Fore.CYAN}Topic: {current_topic} ({time_spent:.1f}/{time_allocated}min){Style.RESET_ALL}")
        print(f"{Fore.GREEN}Type: {question.type.value} | Difficulty: {question.difficulty.value}{Style.RESET_ALL}")
        print(f"\n{Fore.WHITE}{question.text}{Style.RESET_ALL}")
        print(f"\n{Fore.YELLOW}Expected duration: {question.expected_duration_minutes} minutes{Style.RESET_ALL}")
    
    def _get_user_response(self) -> str:
        """Get response from user"""
        print(f"\n{Fore.CYAN}Your response (type 'quit' to end):{Style.RESET_ALL}")
        response_lines = []
        
        try:
            while True:
                line = input("> ")
                if line.strip() == "":
                    break
                response_lines.append(line)
            
            if not response_lines:
                return input("Please provide a response: ")
            
            return "\n".join(response_lines)
        
        except KeyboardInterrupt:
            return "quit"
    
    def _display_evaluation(self, response_result):
        """Display evaluation results"""
        evaluation = response_result["evaluation"]
        session_summary = response_result["session_summary"]
        
        print(f"\n{Fore.GREEN}📊 Evaluation:{Style.RESET_ALL}")
        print(f"   Technical: {evaluation.technical_score:.1f}/10")
        print(f"   Communication: {evaluation.communication_score:.1f}/10")
        print(f"   Completeness: {evaluation.completeness_score:.1f}/10")
        print(f"   Overall: {Fore.YELLOW}{evaluation.overall_score:.1f}/10{Style.RESET_ALL}")
        
        print(f"\n{Fore.BLUE}💬 Feedback:{Style.RESET_ALL}")
        print(f"   {evaluation.feedback}")
        
        if evaluation.strengths:
            print(f"\n{Fore.GREEN}✅ Strengths:{Style.RESET_ALL}")
            for strength in evaluation.strengths:
                print(f"   • {strength}")
        
        if evaluation.areas_for_improvement:
            print(f"\n{Fore.YELLOW}📈 Areas to improve:{Style.RESET_ALL}")
            for area in evaluation.areas_for_improvement:
                print(f"   • {area}")
        
        print(f"\n{Fore.CYAN}📈 Session Progress:{Style.RESET_ALL}")
        print(f"   Questions answered: {session_summary['total_questions']}")
        print(f"   Current average: {session_summary['average_score']:.1f}/10")
        print(f"   Time in topic: {session_summary['time_in_topic']:.1f} minutes")
    
    def _display_final_results(self, end_result):
        """Display final interview results"""
        feedback = end_result["feedback_summary"]
        final_eval = end_result["final_evaluation"]
        metrics = end_result["metrics"]
        
        print(f"\n{Fore.CYAN}{'='*60}{Style.RESET_ALL}")
        print(f"{Fore.WHITE}🏁 FINAL INTERVIEW EVALUATION{Style.RESET_ALL}")
        print(f"{Fore.CYAN}{'='*60}{Style.RESET_ALL}")
        
        print(f"\n{Fore.GREEN}📊 Interview Metrics:{Style.RESET_ALL}")
        print(f"   Total questions: {metrics['total_questions']}")
        print(f"   Session duration: {metrics['session_duration']:.1f} minutes")
        print(f"   Topics covered: {metrics['topics_covered']}")
        print(f"   Final average score: {Fore.YELLOW}{metrics['average_score']:.1f}/10{Style.RESET_ALL}")
        
        print(f"\n{Fore.BLUE}🎯 Overall Performance:{Style.RESET_ALL}")
        print(f"   {feedback['overall_performance']}")
        
        print(f"\n{Fore.GREEN}✅ Key Strengths:{Style.RESET_ALL}")
        for strength in feedback['key_strengths']:
            print(f"   • {strength}")
        
        print(f"\n{Fore.YELLOW}📈 Areas to Improve:{Style.RESET_ALL}")
        for area in feedback['areas_to_improve']:
            print(f"   • {area}")
        
        print(f"\n{Fore.MAGENTA}💡 Recommendations:{Style.RESET_ALL}")
        for rec in feedback['specific_recommendations']:
            print(f"   • {rec}")
        
        # Hiring recommendation
        recommendation = final_eval["final_evaluation"]["hire_recommendation"]
        confidence = final_eval["final_evaluation"]["confidence_level"]
        
        color = Fore.GREEN if recommendation in ["hire", "strong_hire"] else Fore.RED
        print(f"\n{color}🏆 Final Recommendation: {recommendation.upper()} (Confidence: {confidence:.0%}){Style.RESET_ALL}")
        print(f"   {final_eval['final_evaluation']['summary']}")
    
    def _should_continue(self) -> bool:
        """Check if interview should continue"""
        try:
            continue_response = input(f"\n{Fore.CYAN}Continue interview? (y/n): {Style.RESET_ALL}").lower()
            return continue_response in ['y', 'yes', '']
        except KeyboardInterrupt:
            return False


# CLI Command Interface
@click.command()
@click.option('--resume', '-r', required=True, help='Path to resume file')
@click.option('--job-description', '-j', required=True, help='Path to job description file')  
@click.option('--candidate-name', '-n', default='Candidate', help='Candidate name')
def main(resume, job_description, candidate_name):
    """AI Mock Interview Coach - Conduct intelligent technical interviews"""
    
    cli = InterviewCLI()
    
    try:
        asyncio.run(cli.start_interview(resume, job_description, candidate_name))
    except KeyboardInterrupt:
        print(f"\n{Fore.YELLOW}Interview session ended.{Style.RESET_ALL}")
    except Exception as e:
        print(f"\n{Fore.RED}❌ Fatal error: {str(e)}{Style.RESET_ALL}")


if __name__ == "__main__":
    main()