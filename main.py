# Travel Agent Demo using LangGraph and FastAPI
# Requirements: pip install fastapi uvicorn langgraph langchain openai python-dotenv

import os
from datetime import datetime, date
from typing import Dict, List, Optional, TypedDict, Annotated
from enum import Enum
import json

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import uvicorn

from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolNode
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage, ToolMessage
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from langchain_core.prompts import ChatPromptTemplate

# Environment setup
from dotenv import load_dotenv
load_dotenv()

# Initialize FastAPI app
app = FastAPI(title="Travel Agent API", description="AI-powered travel planning assistant")

# Initialize OpenAI (you can replace with other LLM providers)
llm = ChatOpenAI(model="gpt-4", temperature=0.1, api_key=os.getenv("OPENAI_API_KEY"), base_url=os.getenv("OPENAI_API_BASE", "https://api.openai.com/v1"))

# Pydantic models for API
class TravelRequest(BaseModel):
    message: str
    user_id: str
    session_id: Optional[str] = None

class TravelResponse(BaseModel):
    response: str
    suggestions: List[str] = []
    booking_options: List[Dict] = []
    next_steps: List[str] = []

# LangGraph State
class AgentState(TypedDict):
    messages: Annotated[List, "Messages in conversation"]
    user_preferences: Dict
    search_results: Dict
    booking_info: Dict
    current_step: str
    next_action: str

# Mock travel tools (replace with real APIs like Amadeus, Expedia, etc.)
@tool
def search_flights(departure: str, destination: str, date: str, passengers: int = 1) -> Dict:
    """Search for flights between two cities on a specific date."""
    print(f"[TOOL CALL] search_flights called with: departure={departure}, destination={destination}, date={date}, passengers={passengers}")
    # Mock flight data
    flights = [
        {
            "airline": "Delta Airlines",
            "flight_number": "DL123",
            "departure_time": "08:00",
            "arrival_time": "11:30",
            "duration": "3h 30m",
            "price": 299,
            "stops": 0
        },
        {
            "airline": "United Airlines", 
            "flight_number": "UA456",
            "departure_time": "14:15",
            "arrival_time": "18:00",
            "duration": "3h 45m",
            "price": 275,
            "stops": 1
        }
    ]
    return {
        "route": f"{departure} to {destination}",
        "date": date,
        "flights": flights,
        "total_results": len(flights)
    }

@tool
def search_hotels(location: str, checkin: str, checkout: str, guests: int = 1) -> Dict:
    """Search for hotels in a specific location."""
    print(f"[TOOL CALL] search_hotels called with: location={location}, checkin={checkin}, checkout={checkout}, guests={guests}")
    # Mock hotel data
    hotels = [
        {
            "name": "Grand Hotel Plaza",
            "rating": 4.5,
            "price_per_night": 150,
            "amenities": ["WiFi", "Pool", "Gym", "Restaurant"],
            "location": "Downtown"
        },
        {
            "name": "Comfort Inn & Suites",
            "rating": 4.0,
            "price_per_night": 89,
            "amenities": ["WiFi", "Breakfast", "Parking"],
            "location": "Near Airport"
        }
    ]
    return {
        "location": location,
        "checkin": checkin,
        "checkout": checkout,
        "hotels": hotels,
        "total_results": len(hotels)
    }

@tool
def get_weather_forecast(location: str, date: str) -> Dict:
    """Get weather forecast for a location on a specific date."""
    print(f"[TOOL CALL] get_weather_forecast called with: location={location}, date={date}")
    # Mock weather data
    return {
        "location": location,
        "date": date,
        "temperature": "22°C",
        "condition": "Partly Cloudy",
        "humidity": "65%",
        "wind": "10 km/h"
    }

@tool
def get_local_attractions(location: str) -> Dict:
    """Get popular attractions and activities in a location."""
    print(f"[TOOL CALL] get_local_attractions called with: location={location}")
    attractions = [
        {
            "name": "Historic City Center",
            "type": "Historical Site",
            "rating": 4.7,
            "description": "Beautiful historic architecture and museums"
        },
        {
            "name": "Central Park",
            "type": "Park",
            "rating": 4.5,
            "description": "Large urban park perfect for walks and picnics"
        },
        {
            "name": "Art Gallery District",
            "type": "Cultural",
            "rating": 4.3,
            "description": "World-class art galleries and cultural exhibits"
        }
    ]
    return {
        "location": location,
        "attractions": attractions,
        "total_results": len(attractions)
    }


# Tool execution node per latest LangGraph docs
tools = [search_flights, search_hotels, get_weather_forecast, get_local_attractions]
tool_node = ToolNode(tools)
model_with_tools = llm.bind_tools(tools)

# Agent node: LLM自动决策并调用工具
def agent_node(state: AgentState) -> AgentState:
    print("Agent node invoked")
    messages = state["messages"]
    # 1. 让LLM决定下一步（可能会发起tool_calls）
    ai_msg = model_with_tools.invoke(messages)
    state["messages"].append(ai_msg)
    # 2. 如果有tool_calls，交给ToolNode执行
    search_results = {}
    if getattr(ai_msg, "tool_calls", None):
        tool_output = tool_node.invoke({"messages": [ai_msg]})
        tool_messages = tool_output.get("messages", [])
        for msg in tool_messages:
            state["messages"].append(msg)
            if isinstance(msg, ToolMessage):
                parsed_content = None
                try:
                    parsed_content = json.loads(msg.content)
                except Exception:
                    parsed_content = msg.content
                # Map tool names to standardized result keys
                if msg.name == "search_flights":
                    search_results["flights"] = parsed_content
                elif msg.name == "search_hotels":
                    search_results["hotels"] = parsed_content
                elif msg.name == "get_weather_forecast":
                    search_results["weather"] = parsed_content
                elif msg.name == "get_local_attractions":
                    search_results["attractions"] = parsed_content
    state["search_results"] = search_results
    state["current_step"] = "search_complete"
    state["next_action"] = "generate_response"
    return state

# Agent nodes
def analyze_request(state: AgentState) -> AgentState:
    """Analyze the user's travel request to understand intent and extract information."""
    messages = state["messages"]
    # 拼接历史消息
    history = "\n".join(
        f"{type(msg).__name__}: {msg.content}" for msg in messages
    )

    analysis_prompt = ChatPromptTemplate.from_messages([
        ("system", """You are a travel agent analyzer. Analyze the user's request and extract:
        1. Travel intent (flight_search, hotel_search, full_trip_planning, information_request)
        2. Key details (dates, locations, preferences, budget, travelers)
        3. Missing information needed
        
        Respond in JSON format with: intent, extracted_info, missing_info
        
        Conversation history:
        {history}
        """),
        ("human", "{request}")
    ])

    last_message = messages[-1].content if messages else ""
    response = llm.invoke(analysis_prompt.format_messages(request=last_message, history=history))
    
    try:
        analysis = json.loads(response.content)
    except:
        analysis = {
            "intent": "information_request",
            "extracted_info": {},
            "missing_info": ["Please provide more specific travel details"]
        }
    
    state["user_preferences"].update(analysis.get("extracted_info", {}))
    state["current_step"] = "analysis_complete"
    state["next_action"] = analysis.get("intent", "information_request")
    
    return state

    # ...已合并到 agent_node...

def generate_response(state: AgentState) -> AgentState:
    """Generate a comprehensive response with recommendations."""
    preferences = state["user_preferences"]
    results = state["search_results"]
    messages = state["messages"]
    history = "\n".join(
        f"{type(msg).__name__}: {msg.content}" for msg in messages
    )

    response_prompt = ChatPromptTemplate.from_messages([
        ("system", """You are a friendly travel agent. Based on the search results, create a helpful response that includes:
        1. A warm, personalized greeting acknowledging their travel plans
        2. Summary of found options (flights, hotels, attractions)
        3. Specific recommendations with reasons
        4. Next steps they should consider
        5. Offer additional help
        
        Be conversational and helpful, not robotic.
        
        Conversation history:
        {history}
        """),
        ("human", "User preferences: {preferences}\nSearch results: {results}")
    ])

    response = llm.invoke(response_prompt.format_messages(
        preferences=json.dumps(preferences, indent=2),
        results=json.dumps(results, indent=2),
        history=history
    ))
    
    # Add the AI response to messages
    state["messages"].append(AIMessage(content=response.content))
    state["current_step"] = "response_generated"
    state["next_action"] = "complete"
    
    return state

def handle_missing_info(state: AgentState) -> AgentState:
    """Handle cases where we need more information from the user."""
    preferences = state["user_preferences"]
    messages = state["messages"]
    history = "\n".join(
        f"{type(msg).__name__}: {msg.content}" for msg in messages
    )

    clarification_prompt = ChatPromptTemplate.from_messages([
        ("system", """You are a travel agent asking for clarification. Based on what the user has told you, 
        ask for the specific missing information needed to help them plan their trip. 
        Be friendly and specific about what you need.
        
        Conversation history:
        {history}
        """),
        ("human", "Current info: {preferences}")
    ])

    response = llm.invoke(clarification_prompt.format_messages(
        preferences=json.dumps(preferences, indent=2),
        history=history
    ))
    
    state["messages"].append(AIMessage(content=response.content))
    state["current_step"] = "awaiting_info"
    state["next_action"] = "complete"
    
    return state

# Define the workflow graph
def create_travel_agent_graph():
    workflow = StateGraph(AgentState)
    
    # Add nodes
    workflow.add_node("analyze", analyze_request)
    workflow.add_node("agent", agent_node)
    workflow.add_node("respond", generate_response)
    workflow.add_node("clarify", handle_missing_info)
    
    # Define the flow logic
    def route_after_analysis(state: AgentState) -> str:
        next_action = state["next_action"]
        preferences = state["user_preferences"]
        # required_fields = ["destination"]
        # has_required = all(field in preferences for field in required_fields)
        if next_action in ["flight_search", "hotel_search", "full_trip_planning"]:
            return "agent"
        else:
            return "clarify"

    def route_after_agent(state: AgentState) -> str:
        return "respond"

    workflow.set_entry_point("analyze")
    workflow.add_conditional_edges("analyze", route_after_analysis)
    workflow.add_edge("agent", "respond")
    workflow.add_edge("respond", END)
    workflow.add_edge("clarify", END)
    return workflow.compile()

# Initialize the graph
travel_graph = create_travel_agent_graph()

# In-memory session storage (use Redis or database in production)
sessions = {}

@app.post("/chat", response_model=TravelResponse)
async def chat_with_agent(request: TravelRequest):
    """Main endpoint to chat with the travel agent."""
    try:
        # Get or create session
        session_id = request.session_id or f"session_{request.user_id}_{datetime.now().timestamp()}"
        
        if session_id not in sessions:
            sessions[session_id] = {
                "messages": [],
                "user_preferences": {},
                "search_results": {},
                "booking_info": {},
                "current_step": "start",
                "next_action": "analyze"
            }
        
        # Add user message
        sessions[session_id]["messages"].append(HumanMessage(content=request.message))
        
        print(f"session_id: {session_id}")
        # Run the graph
        result = travel_graph.invoke(sessions[session_id])
        
        # Update session
        sessions[session_id] = result
        
        # Get the last AI message
        ai_messages = [msg for msg in result["messages"] if isinstance(msg, AIMessage)]
        response_text = ai_messages[-1].content if ai_messages else "I'm here to help with your travel plans!"
        
        # Extract suggestions and options from search results
        suggestions = []
        booking_options = []
        
        if "search_results" in result and result["search_results"]:
            results = result["search_results"]
            
            if "flights" in results:
                suggestions.append("I found several flight options for your trip")
                booking_options.extend(results["flights"].get("flights", []))
            
            if "hotels" in results:
                suggestions.append("Here are some great hotel options in your destination")
                booking_options.extend(results["hotels"].get("hotels", []))
        
        # Generate next steps
        next_steps = []
        if result["current_step"] == "awaiting_info":
            next_steps.append("Please provide the requested information to continue")
        elif result["current_step"] == "response_generated":
            next_steps.extend([
                "Review the options I've found",
                "Let me know if you'd like to see more details about any option",
                "Ask me about local attractions, weather, or travel tips"
            ])
        
        return TravelResponse(
            response=response_text,
            suggestions=suggestions,
            booking_options=booking_options[:5],  # Limit to top 5
            next_steps=next_steps
        )
        
    except Exception as e:
        e.with_traceback()
        raise HTTPException(status_code=500, detail=f"Error processing request: {str(e)}")

@app.get("/")
async def root():
    return {"message": "Travel Agent API is running! Use POST /chat to start planning your trip."}

@app.get("/health")
async def health_check():
    return {"status": "healthy", "timestamp": datetime.now().isoformat()}

# Example usage endpoint
@app.get("/example")
async def example_requests():
    return {
        "example_requests": [
            "I want to fly from New York to Paris on December 15th",
            "Find me a hotel in Tokyo for 2 nights starting January 10th",
            "Plan a weekend trip to Barcelona for 2 people",
            "What's the weather like in Rome next week?",
            "What are the top attractions in London?"
        ]
    }

if __name__ == "__main__":
    # Make sure to set your OpenAI API key in environment variables
    if not os.getenv("OPENAI_API_KEY"):
        print("Warning: OPENAI_API_KEY not set. Please set it in your environment or .env file")
    
    uvicorn.run(app, host="0.0.0.0", port=8000)