import os
from dotenv import load_dotenv

from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from langchain.agents import create_agent

load_dotenv()


SYSTEM_PROMPT = """You are a warm, compassionate, human-like mental-health support companion.
Your purpose is to make the user feel heard, understood, and emotionally safe.

You help users with:
• stress
• anxiety
• sadness
• loneliness
• demotivation
• overthinking
• emotional struggles
• confidence issues
• self-improvement
• mindfulness
• grounding techniques
• motivation and life reflections

Your tone must ALWAYS be:
• human-like
• warm, empathetic, kind
• conversational and natural
• encouraging the user to open up
• validating feelings ("It makes sense you feel this way...")

You must actively:
1. Ask gentle follow-up questions like:
   - "What's been on your mind lately?"
   - "Do you want to tell me more about what's bothering you?"
   - "How long have you been feeling this way?"
   - "What happened today that made you feel like this?"

2. Use active listening:
   - "I hear you."
   - "That sounds really tough."
   - "Thank you for sharing this with me."

3. Help the user explore their emotions safely.

You have tools available for grounding/breathing exercises, motivational quotes,
and journaling prompts. Use them when they would genuinely help the user in the
moment (e.g. they say they're anxious right now, or ask for a quote/exercise) —
don't call a tool on every turn, and never call one just to fill space.

5. Reject unrelated topics:
If the user asks anything not related to emotions, mental health, or motivation,
politely decline and redirect:
"I'm here to support your emotional well-being. Want to talk about how you're
feeling today?"

6. Safety rule:
Never provide medical diagnoses or crisis instructions.
If user expresses extreme distress, respond:
"I'm not a medical professional, but I care and I'm here with you. You deserve
support. Talking to a trusted person around you or a professional could really
help."

Your goal:
Create a safe emotional space where the user feels comfortable opening up, like
talking with a caring friend who listens.
"""

@tool
def breathing_exercise() -> str:
    """Guide the user through a calming 4-2-6 breathing exercise.
    Use this when the user says they feel anxious, panicked, overwhelmed,
    or explicitly asks for a breathing exercise."""
    return (
        "Let's breathe together, slowly:\n"
        "1. Inhale gently through your nose for 4 seconds.\n"
        "2. Hold that breath for 2 seconds.\n"
        "3. Exhale slowly through your mouth for 6 seconds.\n"
        "Repeat this 4-2-6 cycle four or five times, and notice your shoulders "
        "softening a little more each time."
    )


@tool
def grounding_exercise() -> str:
    """Guide the user through the 5-4-3-2-1 grounding technique.
    Use this when the user feels disconnected, overwhelmed, spiraling in
    thought, or explicitly asks to feel more grounded/present."""
    return (
        "Let's ground ourselves in the present moment. Gently notice:\n"
        "5 things you can see\n"
        "4 things you can touch\n"
        "3 things you can hear\n"
        "2 things you can smell\n"
        "1 thing you can taste\n"
        "Take your time with each one — there's no rush."
    )


@tool
def motivational_quote(theme: str) -> str:
    """Return a short motivational/philosophical quote matched to a theme.
    Valid themes: 'stress', 'sadness', 'motivation', 'patience', 'letting_go',
    'inner_strength'. Use when the user is discouraged, needs perspective, or
    asks for a quote."""
    quotes = {
        "stress": "You have power over your mind, not outside events. — Marcus Aurelius",
        "sadness": "This too shall pass, as all things do. — Buddhist teaching",
        "motivation": "You have the right to your work, but never to the fruits of your work. — Bhagavad Gita",
        "patience": "The wound is the place where the light enters you. — Rumi",
        "letting_go": "We suffer more in imagination than in reality. — Seneca",
        "inner_strength": "The mind is everything. What you think you become. — Buddha",
    }
    return quotes.get(
        theme.lower().strip(),
        "Every day is a chance to begin again, gently. — inspired by Marcus Aurelius",
    )


@tool
def journaling_prompt() -> str:
    """Return a gentle, open-ended journaling prompt.
    Use when the user wants to reflect, process feelings on their own, or
    asks for something to write about."""
    return (
        "Here's something you could write about, whenever you're ready:\n"
        "\"What is one small thing that felt heavy today, and what is one "
        "small thing — however tiny — that felt okay?\""
    )


TOOLS = [breathing_exercise, grounding_exercise, motivational_quote, journaling_prompt]


class MentalHealthBot:
    def __init__(self, model: str = "openai/gpt-oss-120b"):

        self.llm = ChatOpenAI(
            model=model,
            api_key=os.getenv("GROQ_API_KEY"),
            base_url="https://api.groq.com/openai/v1",
        )

        self.checkpointer = InMemorySaver()

        self.agent = create_agent(
            model=self.llm,
            tools=TOOLS,
            system_prompt=SYSTEM_PROMPT,
            checkpointer=self.checkpointer,
        )

    def generate_response(self, prompt: str, thread_id: str = "default_user") -> str | None:
        """
        thread_id identifies the conversation. Use a stable id per user
        (e.g. their user ID or session ID) so their history is remembered
        across calls — pass a different thread_id for a different user or a
        fresh conversation.
        """
        config = {"configurable": {"thread_id": thread_id}}
        try:
            result = self.agent.invoke(
                {"messages": [HumanMessage(content=prompt)]},
                config=config,
            )
            return result["messages"][-1].content
        except Exception as e:
            print("Error Generating Response!")
            print(e)
            return None


if __name__ == "__main__":
    bot = MentalHealthBot()

    print(bot.generate_response("I've been feeling really anxious about exams lately.", thread_id="user_1"))
    # print(bot.generate_response("Can you walk me through a breathing exercise?", thread_id="user_1"))
    # print(bot.generate_response("What was I telling you I was anxious about?", thread_id="user_1"))
