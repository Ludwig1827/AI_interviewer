from typing import List, Dict, Any, Optional
from pydantic import BaseModel, Field


class CandidateProfile(BaseModel):
    name: str
    resume_text: str
    job_description: str
    years_experience: Optional[int] = None
    skills: List[str] = Field(default_factory=list)
    previous_roles: List[str] = Field(default_factory=list)
    education: Optional[str] = None
    target_position: str
    seniority_level: str = Field(default="mid")  # junior, mid, senior, staff
    
    @classmethod
    def from_resume_and_job(cls, resume_text: str, job_description: str, candidate_name: str = "Candidate") -> "CandidateProfile":
        skills = []
        previous_roles = []
        education = None
        years_experience = None
        
        resume_lines = resume_text.lower().split('\n')
        
        for line in resume_lines:
            if 'skills:' in line:
                skills_text = line.split('skills:')[-1].strip()
                skills = [skill.strip() for skill in skills_text.split(',')]
            elif 'experience' in line and 'years' in line:
                words = line.split()
                for i, word in enumerate(words):
                    if word.isdigit() and i + 1 < len(words) and 'year' in words[i + 1]:
                        years_experience = int(word)
                        break
            elif line.strip().startswith('-') and ('corp' in line or 'company' in line or '(' in line):
                previous_roles.append(line.strip())
            elif 'education:' in line:
                education = line.split('education:')[-1].strip()
        
        # Try to extract position title from job description
        target_position = "Software Engineer"  # Default fallback
        
        # Look for common job title patterns
        job_text = job_description.lower()
        if 'software engineer' in job_text or 'developer' in job_text:
            if 'senior' in job_text:
                target_position = "Senior Software Engineer"
            elif 'junior' in job_text:
                target_position = "Junior Software Engineer"
            elif 'backend' in job_text:
                target_position = "Backend Developer"
            elif 'frontend' in job_text or 'front-end' in job_text:
                target_position = "Frontend Developer"
            elif 'full stack' in job_text or 'fullstack' in job_text:
                target_position = "Full Stack Developer"
            else:
                target_position = "Software Engineer"
        elif 'data scientist' in job_text:
            target_position = "Data Scientist"
        elif 'product manager' in job_text:
            target_position = "Product Manager"
        elif 'devops' in job_text:
            target_position = "DevOps Engineer"
        else:
            # Try to find first line that looks like a job title
            job_lines = job_description.split('\n')
            for line in job_lines:
                line_lower = line.strip().lower()
                if (any(title in line_lower for title in ['engineer', 'developer', 'scientist', 'manager']) and 
                    len(line.strip()) < 100):  # Reasonable title length
                    target_position = line.strip()
                    break
        
        seniority_level = "mid"
        if years_experience:
            if years_experience < 3:
                seniority_level = "junior"
            elif years_experience >= 7:
                seniority_level = "senior" 
            elif years_experience >= 10:
                seniority_level = "staff"
        
        return cls(
            name=candidate_name,
            resume_text=resume_text,
            job_description=job_description,
            years_experience=years_experience,
            skills=skills,
            previous_roles=previous_roles,
            education=education,
            target_position=target_position,
            seniority_level=seniority_level
        )