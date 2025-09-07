import time
import json
from datetime import datetime
from typing import Dict, Any, Optional, List
from pathlib import Path
import logging

logger = logging.getLogger(__name__)


class TelemetryCollector:
    def __init__(self, session_id: str):
        self.session_id = session_id
        self.start_time = time.time()
        self.events: List[Dict[str, Any]] = []
        self.metrics: Dict[str, Any] = {
            "session_id": session_id,
            "start_time": datetime.utcnow().isoformat(),
            "agent_metrics": {},
            "performance_metrics": {},
            "error_metrics": {},
            "user_interactions": []
        }
    
    def record_event(self, event_type: str, data: Dict[str, Any], duration: Optional[float] = None):
        """Record a telemetry event"""
        event = {
            "timestamp": datetime.utcnow().isoformat(),
            "event_type": event_type,
            "data": data,
            "duration_seconds": duration
        }
        self.events.append(event)
        
        if event_type == "agent_request":
            self._update_agent_metrics(data, duration)
        elif event_type == "user_interaction":
            self.metrics["user_interactions"].append(event)
        elif event_type == "error":
            self._update_error_metrics(data)
    
    def _update_agent_metrics(self, data: Dict[str, Any], duration: Optional[float]):
        """Update agent-specific metrics"""
        agent_name = data.get("agent_name", "unknown")
        action = data.get("action", "unknown")
        success = data.get("success", False)
        
        if agent_name not in self.metrics["agent_metrics"]:
            self.metrics["agent_metrics"][agent_name] = {
                "total_requests": 0,
                "successful_requests": 0,
                "failed_requests": 0,
                "total_duration": 0.0,
                "actions": {}
            }
        
        agent_metrics = self.metrics["agent_metrics"][agent_name]
        agent_metrics["total_requests"] += 1
        
        if success:
            agent_metrics["successful_requests"] += 1
        else:
            agent_metrics["failed_requests"] += 1
        
        if duration:
            agent_metrics["total_duration"] += duration
        
        if action not in agent_metrics["actions"]:
            agent_metrics["actions"][action] = 0
        agent_metrics["actions"][action] += 1
    
    def _update_error_metrics(self, data: Dict[str, Any]):
        """Update error metrics"""
        error_type = data.get("error_type", "unknown")
        
        if "error_counts" not in self.metrics["error_metrics"]:
            self.metrics["error_metrics"]["error_counts"] = {}
        
        if error_type not in self.metrics["error_metrics"]["error_counts"]:
            self.metrics["error_metrics"]["error_counts"][error_type] = 0
        
        self.metrics["error_metrics"]["error_counts"][error_type] += 1
    
    def update_performance_metrics(self, metrics: Dict[str, Any]):
        """Update performance metrics"""
        self.metrics["performance_metrics"].update(metrics)
    
    def finalize_session(self):
        """Finalize session metrics"""
        self.metrics["end_time"] = datetime.utcnow().isoformat()
        self.metrics["total_duration_seconds"] = time.time() - self.start_time
        
        # Calculate agent averages
        for agent_name, agent_metrics in self.metrics["agent_metrics"].items():
            if agent_metrics["total_requests"] > 0:
                agent_metrics["average_duration"] = agent_metrics["total_duration"] / agent_metrics["total_requests"]
                agent_metrics["success_rate"] = agent_metrics["successful_requests"] / agent_metrics["total_requests"]
    
    def export_metrics(self, output_dir: str = "logs"):
        """Export metrics to file"""
        try:
            output_path = Path(output_dir)
            output_path.mkdir(exist_ok=True)
            
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            metrics_file = output_path / f"telemetry_{self.session_id}_{timestamp}.json"
            
            with open(metrics_file, 'w') as f:
                json.dump({
                    "metrics": self.metrics,
                    "events": self.events
                }, f, indent=2, default=str)
            
            logger.info(f"Telemetry exported to {metrics_file}")
            return str(metrics_file)
            
        except Exception as e:
            logger.error(f"Failed to export telemetry: {str(e)}")
            return None
    
    def get_summary(self) -> Dict[str, Any]:
        """Get a summary of key metrics"""
        self.finalize_session()
        
        total_requests = sum(
            agent["total_requests"] for agent in self.metrics["agent_metrics"].values()
        )
        total_errors = sum(
            self.metrics["error_metrics"].get("error_counts", {}).values()
        )
        
        return {
            "session_id": self.session_id,
            "duration_minutes": self.metrics["total_duration_seconds"] / 60,
            "total_agent_requests": total_requests,
            "total_errors": total_errors,
            "error_rate": total_errors / total_requests if total_requests > 0 else 0,
            "agents_used": list(self.metrics["agent_metrics"].keys()),
            "user_interactions": len(self.metrics["user_interactions"])
        }