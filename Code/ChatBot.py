from BotDefinition import OpenAIBot

engine = "gpt-4o-mini"   # recommended cheap + powerful model

chatbot = OpenAIBot(engine)

while True:
    prompt = input("You: ")

    if prompt.upper() == "END CHAT":
        break

    response = chatbot.generate_response(prompt)
    print("Bot:", response)
