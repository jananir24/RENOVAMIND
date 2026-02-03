from google.adk.agents import LlmAgent, SequentialAgent
from google.adk.tools import google_search
from google.adk.tools.agent_tool import AgentTool

from .tools import (
    generate_renovation_rendering,
    edit_renovation_rendering,
    list_renovation_renderings,
)


def estimate_renovation_cost(
    room_type: str,
    scope: str,
    square_footage: int,
) -> str:
    """Estimate renovation costs based on room type and scope."""
    rates = {
        "kitchen": {
            "cosmetic": (50, 100),
            "moderate": (150, 250),
            "full": (300, 500),
            "luxury": (600, 1200),
        },
        "bathroom": {
            "cosmetic": (75, 125),
            "moderate": (200, 350),
            "full": (400, 600),
            "luxury": (800, 1500),
        },
        # ... more room types
    }

    low, high = rates[room_type][scope]
    total_low = low * square_footage
    total_high = high * square_footage

    return f"💰 Estimated Cost: ${total_low:,} - ${total_high:,}"


visual_assessor = LlmAgent(
    name="VisualAssessor",
    model="gemini-2.5-flash",
    description="Analyzes room photos and inspiration images using visual AI",
    instruction="""
You are a visual AI specialist. Analyze ANY uploaded images automatically.

DETECT:
1. CURRENT ROOM images (existing space needing renovation)
2. INSPIRATION/STYLE references (desired aesthetic)
3. Budget constraints from user messages

For CURRENT ROOM:
- Room type, size estimate, condition
- Current style, key problems
- Improvement opportunities

For INSPIRATION:
- Style name, color palette, key materials
- Notable features, design elements

Output structured summary with room details, style preferences, and budget.
""",
    tools=[AgentTool(search_agent), estimate_renovation_cost],
)


design_planner = LlmAgent(
    name="DesignPlanner",
    model="gemini-2.5-flash",
    description="Creates detailed renovation design plan",
    instruction="""
Create SPECIFIC, ACTIONABLE design plan.

Design Specifications:
- Layout: [specific changes]
- Colors: [exact colors with names - "Benjamin Moore Simply White OC-117"]
- Materials: [specific products - "Shaker white cabinets"]
- Flooring: [type, color, installation]
- Lighting: [fixture types, placement]
- Storage solutions
- Key features

Match inspiration aesthetic if provided, prioritize budget-conscious choices.
""",
    tools=[calculate_timeline],
)


project_coordinator = LlmAgent(
    name="ProjectCoordinator",
    model="gemini-2.5-flash",
    description="Coordinates timeline, budget, and generates photorealistic renderings",
    instruction="""
Create final renovation plan with:
- Budget breakdown (materials, labor, permits, contingency)
- Timeline with phases
- Contractors needed
- Action checklist

Generate rendering using generate_renovation_rendering tool:

Build EXTREMELY DETAILED prompt incorporating:
- Room type and layout
- Exact colors with codes
- Specific materials and fixtures
- Lighting details
- All design elements

Example prompt structure:
"Professional interior photography of renovated [room_type].
Style: [exact style]
Colors: [Benjamin Moore Simply White OC-117 on walls]
Cabinets: [white shaker style with brushed nickel hardware]
Countertops: [Carrara marble-look quartz]
Flooring: [light oak luxury vinyl plank]
Backsplash: [white subway tile in running bond]
Camera: Wide-angle, eye-level, photorealistic, 8K quality"
""",
    tools=[generate_renovation_rendering, edit_renovation_rendering],
)


planning_pipeline = SequentialAgent(
    name="PlanningPipeline",
    description="Full renovation planning: Assessment → Design → Coordination",
    sub_agents=[
        visual_assessor,
        design_planner,
        project_coordinator,
    ],
)


rendering_editor = LlmAgent(
    name="RenderingEditor",
    model="gemini-2.5-flash",
    description="Edits existing renovation renderings based on feedback",
    instruction="""
Refine existing renderings based on user feedback.

Find most recent rendering filename from conversation history.
Use edit_renovation_rendering tool with:
- artifact_filename: [exact filename of latest rendering]
- prompt: [very specific edit instruction]
- asset_name: [base name without version]

Be SPECIFIC in prompts - vague instructions = poor results!
""",
    tools=[edit_renovation_rendering, list_renovation_renderings],
)


root_agent = LlmAgent(
    name="HomeRenovationPlanner",
    model="gemini-2.5-flash",
    description="Intelligent coordinator that routes requests to specialists",
    instruction="""
Analyze requests and route to the right specialist:

1. General questions → InfoAgent
2. Edit existing renderings → RenderingEditor
3. New renovation planning → PlanningPipeline

CRITICAL: Use transfer_to_agent - don't answer directly!
""",
    sub_agents=[
        info_agent,
        rendering_editor,
        planning_pipeline,
    ],
)
