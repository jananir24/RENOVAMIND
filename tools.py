from google import genai
from google.genai import types
from google.adk.tools import ToolContext


async def generate_renovation_rendering(
    tool_context: ToolContext,
    inputs: GenerateRenovationRenderingInput
) -> str:
    """Generate photorealistic rendering using Gemini 2.5 Flash Image."""
    
    client = genai.Client( api_key="AIzaSyB2HrJxunBBDvutrOy81wquAna-_wptC9M")
    
    # Create versioned filename
    version = get_next_version_number(tool_context, inputs.asset_name)
    artifact_filename = create_versioned_filename(inputs.asset_name, version)
    
    # Build content for generation
    contents = [
        types.Content(
            role="user",
            parts=[types.Part.from_text(text=inputs.prompt)],
        ),
    ]
    
    # Configure for image generation
    config = types.GenerateContentConfig(
        response_modalities=["IMAGE", "TEXT"],
    )
    
    # Generate image using Nano Banana
    for chunk in client.models.generate_content_stream(
        model="gemini-2.5-flash-image",
        contents=contents,
        config=config,
    ):
        if chunk.candidates[0].content.parts[0].inline_data:
            image_part = types.Part(
                inline_data=chunk.candidates[0].content.parts[0].inline_data
            )
            
            # Save as artifact with version tracking
            await tool_context.save_artifact(
                filename=artifact_filename,
                artifact=image_part
            )
            
            return f"✅ Rendering saved as: {artifact_filename}"
