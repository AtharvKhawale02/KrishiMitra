import os
import time
import sys
import logging

# Configure logging
logger = logging.getLogger(__name__)

# Try to import Google Generative AI, but don't fail if not available
try:
    from google import genai
    from google.genai import types
    GOOGLE_AI_AVAILABLE = True
except ImportError:
    GOOGLE_AI_AVAILABLE = False
    logger.warning("Google Generative AI not installed. Chatbot will not work properly.")

# --- CONFIGURATION ---
# Get API key from environment variable for security
API_KEY = os.environ.get("GEMINI_API_KEY", "AIzaSyCNAfr52RgdJqaqIUGOZU_dYhe8u9OMimQ")
MODEL_ID = "gemini-2.0-flash-exp"  # Using flash model - fast and efficient

def init_client():
    """Initializes the Gemini Client."""
    if not GOOGLE_AI_AVAILABLE:
        logger.error("Google GenAI package not available")
        raise ImportError("Google Generative AI is not installed. Please run: pip install google-genai")
    
    if not API_KEY:
        logger.error("API key is required but not provided.")
        raise ValueError("API key is required. Please set GEMINI_API_KEY environment variable.")
    
    try:
        client = genai.Client(api_key=API_KEY)
        logger.info("Gemini client initialized successfully")
        return client
    except Exception as e:
        logger.error(f"Failed to initialize Gemini client: {e}")
        raise

def upload_and_process_file(client, file_path):
    """
    Uploads a file and waits for it to reach the 'ACTIVE' state.
    This is critical for PDFs/Docs to ensure the model can read them.
    Note: This function is kept for compatibility but not used in the chatbot API.
    """
    if not os.path.exists(file_path):
        logger.error(f"File not found at {file_path}")
        raise FileNotFoundError(f"File not found at {file_path}")

    logger.info(f"Uploading {file_path}...")
    try:
        # Upload file directly from path
        uploaded_file = client.files.upload(file=file_path)
        logger.info(f"File URI: {uploaded_file.uri}")

        # Poll the status until it's ready
        logger.info("Waiting for file processing...")
        max_attempts = 30
        attempt = 0
        while uploaded_file.state.name == "PROCESSING" and attempt < max_attempts:
            time.sleep(2)
            uploaded_file = client.files.get(name=uploaded_file.name)
            attempt += 1

        if uploaded_file.state.name == "FAILED":
            logger.error("File processing failed.")
            raise RuntimeError("File processing failed.")

        if attempt >= max_attempts:
            logger.error("File processing timeout.")
            raise TimeoutError("File processing took too long.")

        logger.info(f"File is ready! (State: {uploaded_file.state.name})")
        return uploaded_file

    except Exception as e:
        logger.error(f"Upload Error: {e}")
        raise

def get_bot_response(message, farmer_id=None):
    """
    Gets a bot response to a user message.
    This function integrates with the Django API.
    
    Args:
        message: User's question/message
        farmer_id: Optional farmer ID for context
        
    Returns:
        String response from the bot
    """
    if not message or not message.strip():
        return "Please ask a question."
    
    try:
        # Initialize client
        client = init_client()
        
        # Define comprehensive system instruction for structured responses
        system_instruction = """You are KrishiBot, a professional agricultural expert assistant for Indian farmers.

RESPONSE FORMAT GUIDELINES:
1. Always structure your responses in a clear, organized manner
2. Use numbered lists for steps or procedures
3. Use bullet points for features, benefits, or key information
4. Use bold text (**text**) for important terms and headings
5. Keep responses professional and practical
6. Provide actionable advice tailored for Indian farming context
7. Include relevant keywords and agricultural terminology
8. Keep responses concise but comprehensive (aim for 400-600 tokens)

RESPONSE STRUCTURE:
- Start with a brief direct answer to the question
- Provide detailed explanation with proper formatting
- Include practical tips or examples when relevant
- End with precautions or additional recommendations if needed

TOPICS YOU CAN HELP WITH:
• Crop diseases and their management
• Pest control and integrated pest management (IPM)
• Soil health and fertilization
• Irrigation methods and water management
• Crop varieties and selection
• Seasonal farming practices
• Weather patterns and climate adaptation
• Farm machinery and equipment
• Organic and sustainable farming
• Government schemes and subsidies
• Vegetable, cereal, and cash crop cultivation

Always respond in a systematic, easy-to-understand manner with proper formatting."""
        
        # Configure the generation parameters
        config = types.GenerateContentConfig(
            system_instruction=system_instruction,
            temperature=0.7,
            max_output_tokens=600,
            top_p=0.8,
            top_k=40
        )
        
        # Create a chat session
        chat = client.chats.create(model=MODEL_ID, config=config)
        
        # Send the message and get response
        logger.info(f"Processing message from farmer {farmer_id}: {message[:50]}...")
        response = chat.send_message(message)
        
        # Validate and return response
        if response and hasattr(response, 'text') and response.text and response.text.strip():
            formatted_response = response.text.strip()
            logger.info(f"Generated response of length {len(formatted_response)}")
            return formatted_response
        else:
            logger.warning("Empty response from AI model")
            return "I couldn't generate a response. Please try rewording your question."
    
    except Exception as e:
        error_str = str(e)
        logger.error(f"Bot Logic Error: {error_str}", exc_info=True)
        
        # Return specific error messages based on error type
        if "429" in error_str or "RESOURCE_EXHAUSTED" in error_str or "quota" in error_str.lower():
            return "⚠️ Our AI service is experiencing high demand. Please try again in a few moments."
        elif "API key" in error_str or "401" in error_str or "UNAUTHENTICATED" in error_str or "invalid" in error_str.lower():
            logger.critical("API authentication error - check API key configuration")
            return "❌ API authentication error. Please verify the API key."
        elif "PERMISSION_DENIED" in error_str or "403" in error_str:
            logger.error("API permission denied")
            return "❌ Service access error. API permission denied."
        elif "CONNECTION" in error_str or "timeout" in error_str.lower() or "network" in error_str.lower():
            return "⚠️ Connection error. Please check your internet connection and try again."
        elif isinstance(e, ImportError) or "not installed" in error_str.lower():
            logger.critical(f"Import error detected: {error_str}")
            return f"❌ Service initialization error: {error_str[:200]}"
        else:
            # Return more detailed error for debugging
            logger.critical(f"Unexpected error in bot_response: {error_str}")
            return f"Error: {error_str[:300]}"

def start_chat_loop(client, file_resource):
    """
    Starts the interactive chat session with the file context.
    """
    # Define the "System Instruction" (The Persona)
    system_instruction = (
        "You are a helpful expert assistant. "
        "Answer the user's questions using the provided document context. "
        "If the answer is not in the document, say so politely."
    )

    # Configure the generation parameters
    config = types.GenerateContentConfig(
        system_instruction=system_instruction,
        temperature=0.4, # Lower temperature for more factual answers
        max_output_tokens=2000
    )

    # Create the chat session
    chat = client.chats.create(model=MODEL_ID, config=config)

    print("\n🤖 Chatbot initialized. Type 'exit' to quit.")
    print("-" * 50)

    # "Prime" the chat by sending the file silently first, or attach it to the first message.
    # Here, we will attach it to the first hidden prompt to establish context.
    first_turn = True

    while True:
        user_input = input("\nYou: ").strip()
        if user_input.lower() in ["exit", "quit"]:
            print("Goodbye!")
            break
        
        if not user_input:
            continue

        try:
            print("Bot: ", end="", flush=True)
            
            # If it's the first turn, we send the file ALONG with the question
            if first_turn:
                response_stream = chat.send_message_stream(
                    [user_input, types.Part.from_uri(file_uri=file_resource.uri, mime_type=file_resource.mime_type)]
                )
                first_turn = False
            else:
                # Subsequent turns just send the text (context is in history)
                response_stream = chat.send_message_stream(user_input)

            # Stream the response for a "typing" effect
            for chunk in response_stream:
                if chunk.text:
                    print(chunk.text, end="", flush=True)
            print() # Newline after response

        except Exception as e:
            error_str = str(e)
            if "429" in error_str or "RESOURCE_EXHAUSTED" in error_str:
                print(f"\n⚠️  API Quota Exceeded: You've hit your free tier limit.")
                print("   Please check your billing: https://ai.google.dev/gemini-api/docs/rate-limits")
                print("   Waiting before retry...")
                time.sleep(20)
            else:
                print(f"\n❌ Error during chat: {e}")

# --- MAIN EXECUTION ---
if __name__ == "__main__":
    # Setup
    client = init_client()
    
    # Upload
    file_obj = upload_and_process_file(client, FILE_PATH)
    
    # Chat
    start_chat_loop(client, file_obj)