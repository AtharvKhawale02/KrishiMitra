from django.shortcuts import render
from django.views.decorators.csrf import csrf_exempt
from django.utils.decorators import method_decorator
from rest_framework.views import APIView
from rest_framework.response import Response
from rest_framework import status
import logging
import traceback

logger = logging.getLogger(__name__)

def chatbot_page(request):
    """Render the chatbot HTML page"""
    return render(request, 'chatbot.html')

@method_decorator(csrf_exempt, name='dispatch')
class ChatBotAPI(APIView):
    def post(self, request):
        try:
            message = request.data.get("message", "").strip()
            farmer_id = request.data.get("farmer_id", 1)

            logger.info(f"Received chatbot request: {message[:50]}...")

            if not message:
                return Response({"reply": "Please ask a question."})

            # Import here to catch any import errors
            from .bot_logic import get_bot_response
            
            reply = get_bot_response(message, farmer_id)
            logger.info(f"Successfully generated reply of length: {len(reply)}")
            
            return Response({"reply": reply}, status=status.HTTP_200_OK)
            
        except ImportError as e:
            error_msg = f"Import error: {str(e)}"
            logger.error(error_msg, exc_info=True)
            return Response({
                "reply": "⚠️ Chatbot service is initializing. Please ensure all dependencies are installed."
            }, status=status.HTTP_503_SERVICE_UNAVAILABLE)
            
        except Exception as e:
            error_msg = f"Error in chatbot API: {str(e)}"
            logger.error(error_msg, exc_info=True)
            logger.error(traceback.format_exc())
            
            # Return the actual error for debugging
            return Response({
                "reply": f"Error: {str(e)[:300]}"
            }, status=status.HTTP_500_INTERNAL_SERVER_ERROR)

