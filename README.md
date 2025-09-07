# AI Mock Interview Coach System

A production-ready AI-powered mock interview system that conducts intelligent technical interviews using a multi-agent architecture.

## Features

- **Multi-Agent Architecture**: 4 specialized agents (Interviewer, TopicManager, Evaluator, Orchestrator)
- **Dynamic Question Generation**: Context-aware questions based on candidate profile and job requirements
- **Intelligent Topic Management**: Adaptive topic transitions based on performance and time
- **Real-time Evaluation**: Comprehensive scoring with detailed feedback
- **Production Ready**: Comprehensive error handling, logging, and telemetry

## Quick Start

### 1. Setup Environment

```bash
cd mock_interview_system
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Configure API Keys

```bash
cp .env.example .env
# Edit .env and add your OpenAI API key
```

### 3. Run Interview

```bash
python main.py -r data/sample_resume.txt -j data/sample_job_description.txt -n "John Doe"
```

## Architecture

### Agents

1. **InterviewerAgent**: Generates contextual questions and follow-ups
2. **TopicManagerAgent**: Controls topic flow and transitions
3. **EvaluatorAgent**: Evaluates responses and provides feedback
4. **OrchestratorAgent**: Coordinates all agents and manages session state

### Key Components

- **Models**: Pydantic models for type safety and validation
- **CLI Interface**: Interactive command-line interface with colored output
- **Error Handling**: Comprehensive error classification and handling
- **Telemetry**: Performance metrics and session analytics
- **Logging**: Structured logging to console and files

## Usage Examples

### Basic Interview
```bash
python main.py -r path/to/resume.txt -j path/to/job_description.txt
```

### With Custom Candidate Name
```bash
python main.py -r resume.txt -j job_desc.txt -n "Jane Smith"
```

## Configuration

Environment variables in `.env`:
- `OPENAI_API_KEY`: Your OpenAI API key
- `LOG_LEVEL`: Logging level (INFO, DEBUG, WARNING, ERROR)
- `MODEL`: OpenAI model to use (default: gpt-4o-mini)
- `TEMPERATURE`: Model temperature (default: 0.7)
- `MAX_TOKENS`: Maximum tokens per response (default: 1000)

## Project Structure

```
mock_interview_system/
├── src/
│   ├── agents/          # Multi-agent system
│   │   ├── base.py
│   │   ├── interviewer.py
│   │   ├── topic_manager.py
│   │   ├── evaluator.py
│   │   └── orchestrator.py
│   ├── models/          # Data models
│   │   ├── candidate.py
│   │   ├── session.py
│   │   └── topic.py
│   ├── utils/           # Utilities
│   │   ├── llm_client.py
│   │   ├── logger.py
│   │   ├── config.py
│   │   ├── telemetry.py
│   │   └── error_handler.py
│   └── cli/             # CLI interface
│       └── interview_cli.py
├── data/                # Sample data
├── logs/                # Log files
├── main.py             # Entry point
└── requirements.txt
```

## Error Handling

The system includes comprehensive error handling:
- API failures with retry logic
- Network timeout handling
- Input validation
- Graceful degradation
- Detailed error logging

## Telemetry

Session metrics are automatically collected:
- Agent performance metrics
- Response times
- Success/failure rates
- User interaction patterns
- Error statistics

## Sample Output

```
🎯 AI Mock Interview Coach
✅ Profile loaded:
   Name: John Doe
   Position: Senior Backend Engineer
   Experience: 5 years
   Seniority: senior

🚀 Interview Started!
   Session ID: abc123...
   Topics planned: 5
   Current topic: System Design

============================================================
Question #1
Topic: System Design (0.0/15min)
Type: system_design | Difficulty: high

Design a URL shortening service like bit.ly that can handle 100M URLs per day...

Expected duration: 15 minutes

Your response (type 'quit' to end):
> 
```

## Production Considerations

- **API Key Security**: Store API keys securely, never commit to version control
- **Rate Limiting**: Built-in retry logic handles API rate limits
- **Monitoring**: Telemetry data can be integrated with monitoring systems
- **Scalability**: Agent architecture supports horizontal scaling
- **Customization**: Easy to extend with new agents or evaluation criteria

## License

MIT License - See LICENSE file for details