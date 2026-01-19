#!/usr/bin/env python
import json
from typing import List, Dict
from pydantic import BaseModel, Field
from crewai import LLM
from crewai.flow.flow import Flow, listen, start
from researcher_content.crews.content_crew.content_crew import ContentCrew

# Define our models for structured data
class Section(BaseModel):
    title: str = Field(description="Title of the section")
    description: str = Field(description="Brief description of what the section should cover")

class GuideOutline(BaseModel):
    title: str = Field(description="Title of the guide")
    introduction: str = Field(description="Introduction to the topic")
    target_audience: str = Field(description="Description of the target audience")
    sections: List[Section] = Field(description="List of sections in the guide")
    conclusion: str = Field(description="Conclusion or summary of the guide")

# Define our flow state
class GuideCreatorState(BaseModel):
    topic: str = ""
    audience_level: str = ""
    guide_outline: GuideOutline = None
    sections_content: Dict[str, str] = {}

class GuideCreatorFlow(Flow[GuideCreatorState]):
    """Flow for creating a comprehensive guide on any topic"""

    @start()
    def get_user_input(self):
        """Get input from the user about the guide topic and audience"""
        print("\n=== Create Your Comprehensive Guide ===\n")
        import os

        # Priority 1: Check if already set in state (passed via kickoff)
        # Priority 2: Check Environment Variables
        # Priority 3: Try interactive input
        # Priority 4: Fallback to defaults

        if not self.state.topic:
            self.state.topic = os.getenv("FLOW_TOPIC")
            if not self.state.topic:
                try:
                    self.state.topic = input("What topic would you like to create a guide for? ").strip()
                except (EOFError, Exception):
                    self.state.topic = "Artificial Intelligence" # EDIT THIS DEFAULT TOPIC
                    print(f"Using default topic: {self.state.topic}")

        if not self.state.audience_level:
            self.state.audience_level = os.getenv("FLOW_AUDIENCE")
            if not self.state.audience_level:
                try:
                    audience = input("Who is your target audience? (beginner/intermediate/advanced) ").lower().strip()
                    if audience in ["beginner", "intermediate", "advanced"]:
                        self.state.audience_level = audience
                    else:
                        self.state.audience_level = "beginner"
                except (EOFError, Exception):
                    self.state.audience_level = "beginner" # EDIT THIS DEFAULT AUDIENCE
                    print(f"Using default audience: {self.state.audience_level}")

        print(f"\nCreating a guide on {self.state.topic} for {self.state.audience_level} audience...\n")
        return self.state

    @listen(get_user_input)
    def create_guide_outline(self, state):
        """Create a structured outline for the guide using a direct LLM call"""
        print("Creating guide outline...")

        # Initialize the LLM - Use gemini/ prefix for LiteLLM/CrewAI to recognize the provider correctly
        llm = LLM(model="ollama/qwen2.5:1.5b")

        # Create the messages for the outline
        messages = [
            {"role": "system", "content": "You are a helpful assistant designed to output complex JSON objects. Return ONLY valid JSON."},
            {"role": "user", "content": f"""
            Create a detailed outline for a comprehensive guide on "{state.topic}" for {state.audience_level} level learners.

            The outline MUST be a JSON object with the following structure:
            {{
                "title": "Compelling Title",
                "introduction": "Brief introduction text",
                "target_audience": "Description of learners",
                "sections": [
                    {{
                        "title": "Section Title",
                        "description": "What this section covers"
                    }}
                ],
                "conclusion": "Summary text"
            }}

            Provide 4-6 main sections. Return ONLY the JSON.
            """}
        ]

        # Make the LLM call
        try:
            print(f"Calling LLM for topic: {state.topic}")
            response = llm.call(messages=messages)
            print("LLM call successful")
        except Exception as e:
            print(f"Error calling LLM: {str(e)}")
            raise e

        # Clean the response - extract JSON content using regex
        import re
        raw_response = response.strip()
        print(f"Raw response length: {len(raw_response)}")
        
        # Try to find JSON content between { and }
        json_match = re.search(r'(\{.*\})', raw_response, re.DOTALL)
        if json_match:
            raw_response = json_match.group(1)
        else:
            # Fallback to cleaning markdown blocks
            if raw_response.startswith("```json"):
                raw_response = raw_response[7:-3].strip()
            elif raw_response.startswith("```"):
                raw_response = raw_response[3:-3].strip()

        # Parse the JSON response
        try:
            outline_dict = json.loads(raw_response)
            self.state.guide_outline = GuideOutline(**outline_dict)
        except Exception as e:
            print(f"Error parsing JSON: {str(e)}")
            print(f"Raw response was: {raw_response}")
            raise e

        # Save the outline to a file
        import os
        if not os.path.exists("output"):
            os.makedirs("output")
            
        with open("output/guide_outline.json", "w") as f:
            json.dump(outline_dict, f, indent=2)

        print(f"Guide outline created with {len(self.state.guide_outline.sections)} sections")
        return self.state.guide_outline

    @listen(create_guide_outline)
    def write_and_compile_guide(self, outline):
        """Write all sections and compile the guide"""
        print("Writing guide sections and compiling...")
        completed_sections = []

        # Process sections one by one to maintain context flow
        for section in outline.sections:
            print(f"Processing section: {section.title}")

            # Build context from previous sections
            previous_sections_text = ""
            if completed_sections:
                previous_sections_text = "# Previously Written Sections\n\n"
                for title in completed_sections:
                    previous_sections_text += f"## {title}\n\n"
                    previous_sections_text += self.state.sections_content.get(title, "") + "\n\n"
            else:
                previous_sections_text = "No previous sections written yet."

            # Run the content crew for this section
            result = ContentCrew().crew().kickoff(inputs={
                "section_title": section.title,
                "section_description": section.description,
                "audience_level": self.state.audience_level,
                "previous_sections": previous_sections_text,
                "draft_content": ""
            })

            # Store the content
            self.state.sections_content[section.title] = result.raw
            completed_sections.append(section.title)
            print(f"Section completed: {section.title}")

        # Compile the final guide
        guide_content = f"# {outline.title}\n\n"
        guide_content += f"## Introduction\n\n{outline.introduction}\n\n"

        # Add each section in order
        for section in outline.sections:
            section_content = self.state.sections_content.get(section.title, "")
            guide_content += f"\n\n{section_content}\n\n"

        # Add conclusion
        guide_content += f"## Conclusion\n\n{outline.conclusion}\n\n"

        # Save the guide
        with open("output/complete_guide.md", "w") as f:
            f.write(guide_content)

        print("\nComplete guide compiled and saved to output/complete_guide.md")
        return "Guide creation completed successfully"

def kickoff():
    """Run the guide creator flow"""
    GuideCreatorFlow().kickoff()
    print("\n=== Flow Complete ===")
    print("Your comprehensive guide is ready in the output directory.")
    print("Open output/complete_guide.md to view it.")

def plot():
    """Generate a visualization of the flow"""
    flow = GuideCreatorFlow()
    flow.plot("guide_creator_flow")
    print("Flow visualization saved to guide_creator_flow.html")

if __name__ == "__main__":
    kickoff()
    plot()