from django.urls import path
from .views import ChatBotAPI, chatbot_page

urlpatterns = [
    path("", chatbot_page),  # Render the chatbot HTML page at /chat/ or /api/chatbot/
    path("chat/", ChatBotAPI.as_view()),  # API endpoint for chat messages at /chat/chat/ or /api/chatbot/chat/
]
