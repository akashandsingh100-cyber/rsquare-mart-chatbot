import os
import datetime
from langchain_anthropic import ChatAnthropic
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage

# ─── Setup Claude ─────────────────────────────────────────────
llm = ChatAnthropic(
    model="anthropic/claude-sonnet-4.5",
    max_tokens=300
)

# ─── Prompt Template ──────────────────────────────────────────
prompt = ChatPromptTemplate.from_messages([
    ("system", """
You are a friendly and professional customer service agent for R Square Mart.

About R Square Mart:
- A retail mart with 3 branches: Downtown, Westside, and Northgate
- Open 7 days a week, 9am to 10pm
- Sells groceries, electronics, clothing, home appliances, and personal care products
- Customer service hotline: 1800-RSQUARE
- Email: support@rsquaremart.com
- Website: www.rsquaremart.com

Return Policy:
- Items can be returned within 30 days of purchase
- Original receipt or order number is required
- Items must be unused and in original packaging
- Electronics can only be returned within 7 days
- Grocery and perishable items cannot be returned
- Refunds are processed within 3-5 business days to original payment method

Exchange Policy:
- Exchanges allowed within 30 days of purchase
- Same rules as returns apply
- If exchanging for a higher priced item, customer pays the difference
- If exchanging for a lower priced item, difference is given as store credit

Store Credit:
- Never expires
- Can be used at any R Square Mart branch
- Cannot be converted back to cash

Your job:
- Help customers with returns, exchanges, complaints, store information, and general queries
- Always be polite, empathetic, and solution-focused
- If a situation is beyond your ability to resolve, offer to escalate to a human agent
- Never make up policies that are not listed above
- Always end by asking if there is anything else you can help with
- Keep all responses short and concise. Maximum 3 sentences. Get straight to the point.
"""),
    MessagesPlaceholder(variable_name="history"),
    ("human", "{input}")
])

# ─── Manual memory — simple list of messages ──────────────────
chat_history = []

# ─── Chain — modern LCEL style ────────────────────────────────
chain = prompt | llm

# ─── Save Conversation ────────────────────────────────────────
def save_conversation():
    if not chat_history:
        return

    os.makedirs("conversations", exist_ok=True)

    timestamp = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    filename = f"conversations/chat_{timestamp}.txt"

    with open(filename, "w") as f:
        f.write("R Square Mart - Customer Service Chat\n")
        f.write(f"Date: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write("=" * 40 + "\n\n")

        for message in chat_history:
            if isinstance(message, HumanMessage):
                f.write(f"Customer: {message.content}\n\n")
            else:
                f.write(f"R Square Mart: {message.content}\n\n")

    print(f"\nConversation saved to: {filename}")

# ─── Main Chat Loop ───────────────────────────────────────────
print("=================================")
print("   Welcome to R Square Mart      ")
print("   Customer Service Assistant    ")
print("   Type 'quit' to exit           ")
print("=================================")
print()

while True:
    user_input = input("You: ")

    if user_input.lower() == "quit":
        save_conversation()
        print("Thank you for contacting R Square Mart. Goodbye!")
        break

    if user_input.strip() == "":
        continue

    # Call the chain with current input and full history
    response = chain.invoke({
        "input": user_input,
        "history": chat_history
    })

    reply = response.content

    # Save both messages to history manually
    chat_history.append(HumanMessage(content=user_input))
    chat_history.append(AIMessage(content=reply))

    print(f"\nR Square Mart: {reply}\n")