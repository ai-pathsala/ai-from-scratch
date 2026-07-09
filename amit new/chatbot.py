from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage

# .env থেকে API key লোড করো
load_dotenv()

# =============================================
# LLM তৈরি করো
# =============================================
llm = ChatGroq(
    model="llama-3.1-8b-instant",
    temperature=0.7   # 0 = boring, 1 = creative
)

# =============================================
# Chat History — এটাই chatbot-কে "মনে রাখতে" সাহায্য করে
# =============================================
chat_history = [
    # SystemMessage = chatbot-এর personality set করো
    SystemMessage(content="""তুমি একজন বন্ধুত্বপূর্ণ AI assistant।
    তুমি বাংলা ও ইংরেজি দুটোতেই কথা বলতে পারো।
    user যে ভাষায় কথা বলবে, তুমিও সেই ভাষায় উত্তর দেবে।
    উত্তর সংক্ষিপ্ত ও সহজ রাখবে।""")
]

# =============================================
# chat() function — একটা message পাঠাও, উত্তর পাও
# =============================================
def chat(user_message: str) -> str:
    # ১. user-এর message history-তে add করো
    chat_history.append(HumanMessage(content=user_message))
    
    # ২. পুরো history LLM-কে দাও
    response = llm.invoke(chat_history)
    
    # ৩. LLM-এর উত্তর history-তে save করো
    chat_history.append(AIMessage(content=response.content))
    
    # ৪. উত্তর return করো
    return response.content

# =============================================
# MAIN — chatbot চালাও
# =============================================
print("=" * 50)
print("🤖 Chatbot চালু হয়েছে!")
print("💡 'quit' টাইপ করলে বন্ধ হবে")
print("💡 'clear' টাইপ করলে history মুছবে")
print("=" * 50)

while True:
    # user-এর input নাও
    user_input = input("\n👤 তুমি: ").strip()
    
    # খালি input ignore করো
    if not user_input:
        continue
    
    # quit করার option
    if user_input.lower() in ['quit', 'exit', 'বন্ধ']:
        print("\n🤖 Bot: ধন্যবাদ! আবার কথা হবে। 👋")
        break
    
    # history clear করার option
    if user_input.lower() == 'clear':
        # শুধু SystemMessage রেখে বাকি সব মুছে দাও
        chat_history.clear()
        chat_history.append(
            SystemMessage(content="""তুমি একজন বন্ধুত্বপূর্ণ AI assistant।
            তুমি বাংলা ও ইংরেজি দুটোতেই কথা বলতে পারো।""")
        )
        print("🤖 Bot: History মুছে গেছে! নতুন করে শুরু করো।")
        continue
    
    # LLM-কে পাঠাও, উত্তর দেখাও
    print("\n🤖 Bot: ", end="", flush=True)
    response = chat(user_input)
    print(response)
    
    # কতটা কথা হয়েছে দেখাও (SystemMessage বাদ দিয়ে)
    turns = (len(chat_history) - 1) // 2
    print(f"\n   [💬 মোট {turns}টা কথা হয়েছে | 'clear' দিলে মুছবে]")
