import os
import datetime
import pandas as pd
from langchain_anthropic import ChatAnthropic
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage
from langchain_core.tools import tool

# ─── Load Orders from Excel ───────────────────────────────────
def load_orders_from_excel(filepath: str) -> dict:
    df = pd.read_excel(filepath)

    orders = {}

    # Group rows by order_id since one order can have multiple items
    for order_id, group in df.groupby("order_id"):
        order_id_str = str(order_id)
        first_row = group.iloc[0]

        # Build items list from all rows of this order
        items = []
        for _, row in group.iterrows():
            items.append({
                "name": str(row["item_name"]),
                "category": str(row["category"]).lower(),
                "price": float(row["price"])
            })

        orders[order_id_str] = {
            "order_id": order_id_str,
            "customer_name": str(first_row["customer_name"]),
            "date_purchased": str(first_row["date_purchased"])[:10],
            "items": items,
            "total": float(first_row["total"]),
            "payment_method": str(first_row["payment_method"]),
            "status": str(first_row["status"])
        }

    return orders


# ─── Load the Excel file ──────────────────────────────────────
EXCEL_FILE = "orders.xlsx"

if not os.path.exists(EXCEL_FILE):
    print(f"ERROR: '{EXCEL_FILE}' not found.")
    print("Please place your orders.xlsx file in this folder:")
    print(f"  {os.getcwd()}")
    exit()

ORDERS = load_orders_from_excel(EXCEL_FILE)
print(f"Loaded {len(ORDERS)} orders from {EXCEL_FILE}")


# ─── Tools ────────────────────────────────────────────────────

@tool
def lookup_order(order_id: str) -> str:
    """
    Look up an order by its order ID.
    Use this when a customer mentions an order number or wants
    to check the status of a specific order.
    """
    order = ORDERS.get(str(order_id))

    if not order:
        return f"No order found with ID {order_id}."

    # Calculate days since purchase
    purchase_date = datetime.datetime.strptime(
        order["date_purchased"], "%Y-%m-%d"
    )
    days_since = (datetime.datetime.now() - purchase_date).days

    # Check return eligibility for each item
    item_lines = []
    for item in order["items"]:
        category = item["category"]

        if category == "electronics":
            eligible = days_since <= 7
            policy = "7-day electronics return policy"
        elif category == "grocery":
            eligible = False
            policy = "groceries cannot be returned"
        else:
            eligible = days_since <= 30
            policy = "30-day return policy"

        status = "ELIGIBLE for return" if eligible else "NOT eligible for return"
        item_lines.append(
            f"  - {item['name']} (${item['price']:.2f}): {status} [{policy}]"
        )

    items_text = "\n".join(item_lines)

    return f"""
Order ID: {order['order_id']}
Customer: {order['customer_name']}
Purchase Date: {order['date_purchased']} ({days_since} days ago)
Payment Method: {order['payment_method']}
Order Total: ${order['total']:.2f}
Status: {order['status']}

Items:
{items_text}
"""


@tool
def check_store_stock(item_name: str, branch: str) -> str:
    """
    Check if an item is in stock at a specific branch.
    Use this when a customer asks about product availability.
    """
    STOCK = {
        "downtown": ["Samsung TV", "HDMI Cable", "Nike Shoes", "Mixer Grinder"],
        "westside": ["Cotton Bedsheet", "Pillow Covers", "Nike Shoes", "Mixer Grinder"],
        "northgate": ["Samsung TV", "Cotton Bedsheet", "HDMI Cable"]
    }

    branch_lower = branch.lower()
    item_lower = item_name.lower()

    if branch_lower not in STOCK:
        return f"Branch '{branch}' not found. Available branches: Downtown, Westside, Northgate."

    matches = [
        item for item in STOCK[branch_lower]
        if item_lower in item.lower() or item.lower() in item_lower
    ]

    if matches:
        return f"'{item_name}' is available at {branch.title()} branch."
    else:
        return f"'{item_name}' is currently out of stock at {branch.title()} branch."


# ─── Setup Claude with Tools ──────────────────────────────────
llm = ChatAnthropic(
    model="anthropic/claude-sonnet-4.5",
    max_tokens=1500
)

llm_with_tools = llm.bind_tools([lookup_order, check_store_stock])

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
- When a customer mentions an order number, ALWAYS use the lookup_order tool
- When a customer asks about stock or availability, use the check_store_stock tool
- Always be polite, empathetic, and solution-focused
- If a situation is beyond your ability to resolve, offer to escalate to a human agent
- Never make up policies that are not listed above
- Always end by asking if there is anything else you can help with
- Keep all responses short and concise. Maximum 3 sentences. Get straight to the point.
"""),
    MessagesPlaceholder(variable_name="history"),
    ("human", "{input}")
])

# ─── Chat History ─────────────────────────────────────────────
chat_history = []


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
            elif isinstance(message, AIMessage) and message.content:
                f.write(f"R Square Mart: {message.content}\n\n")

    print(f"\nConversation saved to: {filename}")


# ─── Run One Turn ─────────────────────────────────────────────
def run_turn(user_input: str):

    prompt_input = {
        "input": user_input,
        "history": chat_history
    }

    messages = prompt.invoke(prompt_input).to_messages()
    response = llm_with_tools.invoke(messages)

    if response.tool_calls:

        chat_history.append(HumanMessage(content=user_input))
        chat_history.append(response)

        tool_map = {
            "lookup_order": lookup_order,
            "check_store_stock": check_store_stock
        }

        for tool_call in response.tool_calls:
            tool_name = tool_call["name"]
            tool_args = tool_call["args"]
            tool_id = tool_call["id"]

            tool_fn = tool_map[tool_name]
            tool_result = tool_fn.invoke(tool_args)

            chat_history.append(
                ToolMessage(content=str(tool_result), tool_call_id=tool_id)
            )

        final_messages = prompt.invoke({
            "input": "",
            "history": chat_history
        }).to_messages()

        final_response = llm_with_tools.invoke(final_messages)
        reply = final_response.content

        chat_history.append(AIMessage(content=reply))

    else:
        reply = response.content
        chat_history.append(HumanMessage(content=user_input))
        chat_history.append(AIMessage(content=reply))

    return reply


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

    reply = run_turn(user_input)
    print(f"\nR Square Mart: {reply}\n")