import os
import datetime
import pandas as pd
from langchain_anthropic import ChatAnthropic
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage
from langchain_core.tools import tool
from pydantic import BaseModel, Field
from typing import Literal

# ─── Load Orders from Excel ───────────────────────────────────
def load_orders_from_excel(filepath: str) -> dict:
    df = pd.read_excel(filepath)
    orders = {}

    for order_id, group in df.groupby("order_id"):
        order_id_str = str(order_id)
        first_row = group.iloc[0]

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


# ─── Load Stock from Excel ────────────────────────────────────
def load_stock_from_excel(filepath: str) -> list:
    df = pd.read_excel(filepath)

    df["item_name"] = df["item_name"].astype(str).str.strip()
    df["category"]  = df["category"].astype(str).str.strip().str.lower()
    df["branch"]    = df["branch"].astype(str).str.strip().str.lower()
    df["in_stock"]  = df["in_stock"].astype(str).str.strip().str.lower()
    df["quantity"]  = pd.to_numeric(df["quantity"], errors="coerce").fillna(0).astype(int)
    df["price"]     = pd.to_numeric(df["price"], errors="coerce").fillna(0.0)

    return df.to_dict(orient="records")


# ─── Load Files ───────────────────────────────────────────────
ORDERS_FILE = "orders.xlsx"
STOCK_FILE  = "stock.xlsx"

if not os.path.exists(ORDERS_FILE):
    print(f"ERROR: '{ORDERS_FILE}' not found in {os.getcwd()}")
    exit()

if not os.path.exists(STOCK_FILE):
    print(f"ERROR: '{STOCK_FILE}' not found in {os.getcwd()}")
    exit()

ORDERS = load_orders_from_excel(ORDERS_FILE)
STOCK  = load_stock_from_excel(STOCK_FILE)

print(f"Loaded {len(ORDERS)} orders from {ORDERS_FILE}")
print(f"Loaded {len(STOCK)} stock records from {STOCK_FILE}")


# ─── Structured Output Models ─────────────────────────────────
# These define the exact shape of data we want Claude to return
# for the returns agent

class ReturnDecision(BaseModel):
    """Structured response for return and exchange requests."""

    decision: Literal["eligible", "not_eligible", "needs_more_info"] = Field(
        description="The return eligibility decision"
    )
    order_id: str = Field(
        description="The order ID being discussed. Use 'unknown' if not provided."
    )
    customer_name: str = Field(
        description="The customer's name. Use 'unknown' if not found."
    )
    reason: str = Field(
        description="Clear explanation of why the decision was made"
    )
    next_step: Literal["refund", "exchange", "store_credit", "escalate", "provide_order_id"] = Field(
        description="The recommended next step"
    )
    message_to_customer: str = Field(
        description="The actual response shown to the customer. Friendly and concise. Max 3 sentences."
    )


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

    purchase_date = datetime.datetime.strptime(
        order["date_purchased"], "%Y-%m-%d"
    )
    days_since = (datetime.datetime.now() - purchase_date).days

    item_lines = []
    for item in order["items"]:
        category = item["category"]

        if category == "electronics":
            eligible = days_since <= 7
            policy   = "7-day electronics return policy"
        elif category == "grocery":
            eligible = False
            policy   = "groceries cannot be returned"
        else:
            eligible = days_since <= 30
            policy   = "30-day return policy"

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
    Use this when a customer asks about product availability or stock.
    """
    item_lower   = item_name.strip().lower()
    branch_lower = branch.strip().lower()

    valid_branches = ["downtown", "westside", "northgate"]
    if branch_lower not in valid_branches:
        return (
            f"Branch '{branch}' not found. "
            f"Available branches: Downtown, Westside, Northgate."
        )

    matches = [
        record for record in STOCK
        if branch_lower == record["branch"]
        and (
            item_lower in record["item_name"].lower()
            or record["item_name"].lower() in item_lower
        )
    ]

    if not matches:
        other_matches = [
            record for record in STOCK
            if item_lower in record["item_name"].lower()
            and record["in_stock"] in ["yes", "true", "1"]
            and record["quantity"] > 0
        ]

        if other_matches:
            other_branches = list(set([r["branch"].title() for r in other_matches]))
            return (
                f"'{item_name}' is not available at {branch.title()} branch. "
                f"However it is available at: {', '.join(other_branches)}."
            )
        else:
            return f"'{item_name}' is currently not available at any branch."

    result_lines = []
    for record in matches:
        in_stock = record["in_stock"] in ["yes", "true", "1"]
        qty      = record["quantity"]

        if in_stock and qty > 0:
            result_lines.append(
                f"  - {record['item_name']} | "
                f"Price: ${record['price']:.2f} | "
                f"Quantity: {qty} | "
                f"Status: In Stock"
            )
        else:
            result_lines.append(
                f"  - {record['item_name']} | "
                f"Price: ${record['price']:.2f} | "
                f"Status: Out of Stock"
            )

    result_text = "\n".join(result_lines)
    return (
        f"Stock at {branch.title()} branch for '{item_name}':\n"
        f"{result_text}"
    )


@tool
def list_available_items(branch: str) -> str:
    """
    List all available items at a specific branch.
    Use this when a customer asks what products are available
    at a branch without specifying an item.
    """
    branch_lower = branch.strip().lower()

    valid_branches = ["downtown", "westside", "northgate"]
    if branch_lower not in valid_branches:
        return (
            f"Branch '{branch}' not found. "
            f"Available branches: Downtown, Westside, Northgate."
        )

    available = [
        record for record in STOCK
        if record["branch"] == branch_lower
        and record["in_stock"] in ["yes", "true", "1"]
        and record["quantity"] > 0
    ]

    if not available:
        return f"No items currently in stock at {branch.title()} branch."

    by_category = {}
    for record in available:
        cat = record["category"].title()
        if cat not in by_category:
            by_category[cat] = []
        by_category[cat].append(
            f"{record['item_name']} (${record['price']:.2f}, qty: {record['quantity']})"
        )

    result_lines = [f"Available items at {branch.title()} branch:\n"]
    for category, items in by_category.items():
        result_lines.append(f"{category}:")
        for item in items:
            result_lines.append(f"  - {item}")

    return "\n".join(result_lines)


# ─── Setup Claude ─────────────────────────────────────────────
llm = ChatAnthropic(
    model="anthropic/claude-sonnet-4.5",
    max_tokens=500
)

# Returns agent uses structured output — no tools needed
# because it first gets tool results via the tool-calling agent
returns_llm = llm.with_structured_output(ReturnDecision)

# Stock and general agents use tools
llm_with_tools = llm.bind_tools([
    lookup_order,
    check_store_stock,
    list_available_items
])


# ─── Router ───────────────────────────────────────────────────
router_llm = ChatAnthropic(
    model="anthropic/claude-sonnet-4.5",
    max_tokens=10
)

router_prompt = ChatPromptTemplate.from_messages([
    ("system", """
You are a query classifier for a retail customer service system.
Classify the customer message into exactly one of these categories:

- returns  → customer wants to return or exchange an item
- stock    → customer asking about product availability or stock
- general  → store info, timings, policies, complaints, or anything else

Reply with ONE word only: returns, stock, or general
"""),
    ("human", "{input}")
])

router_chain = router_prompt | router_llm


def detect_route(user_input: str) -> str:
    result = router_chain.invoke({"input": user_input})
    route  = result.content.strip().lower()

    if route not in ["returns", "stock", "general"]:
        return "general"

    return route


# ─── Shared Context ───────────────────────────────────────────
SHARED_CONTEXT = """
About R Square Mart:
- 3 branches: Downtown, Westside, Northgate
- Open 7 days a week, 9am to 10pm
- Sells groceries, electronics, clothing, home appliances, personal care
- Hotline: 1800-RSQUARE | Email: support@rsquaremart.com

Return Policy:
- 30 days for most items — unused, in original packaging, with receipt
- Electronics: 7 days only
- Groceries: cannot be returned
- Refunds: 3-5 business days to original payment method

Exchange Policy:
- Same rules as returns
- Higher priced exchange: customer pays difference
- Lower priced exchange: difference given as store credit

Store Credit:
- Never expires, usable at any branch, cannot be converted to cash
"""


# ─── Agent Prompts ────────────────────────────────────────────

# Returns agent — two stage process
# Stage A: use tools to look up order data
# Stage B: use structured output to form the decision

returns_tool_prompt = ChatPromptTemplate.from_messages([
    ("system", f"""
You are a returns and exchange specialist for R Square Mart.
{SHARED_CONTEXT}
Your job:
- When an order number is mentioned, use the lookup_order tool
- If no order number is given, ask the customer for it
- Gather all the information needed to make a return decision
"""),
    MessagesPlaceholder(variable_name="history"),
    ("human", "{input}")
])

returns_decision_prompt = ChatPromptTemplate.from_messages([
    ("system", f"""
You are a returns and exchange specialist for R Square Mart.
{SHARED_CONTEXT}
Based on the order information and conversation history provided,
make a structured return decision.

Rules:
- Electronics: eligible only if purchased within 7 days
- Groceries: never eligible
- Everything else: eligible if purchased within 30 days
- If order was not found or no order number given: needs_more_info
- next_step options:
    refund         → item is eligible, customer wants money back
    exchange       → item is eligible, customer wants to swap
    store_credit   → item not eligible but offer store credit as goodwill
    escalate       → complex issue needing human agent
    provide_order_id → customer hasn't given order number yet
"""),
    MessagesPlaceholder(variable_name="history"),
    ("human", "Based on the above conversation, make the return decision now.")
])

stock_prompt = ChatPromptTemplate.from_messages([
    ("system", f"""
You are a stock and availability specialist for R Square Mart.
{SHARED_CONTEXT}
Your job:
- Use check_store_stock tool when asked about a specific item
- Use list_available_items tool when customer asks what is available at a branch
- If item is out of stock suggest checking another branch
- Always mention the price when sharing stock information
- Maximum 3 sentences. Get straight to the point.
"""),
    MessagesPlaceholder(variable_name="history"),
    ("human", "{input}")
])

general_prompt = ChatPromptTemplate.from_messages([
    ("system", f"""
You are a general customer service agent for R Square Mart.
{SHARED_CONTEXT}
Your job:
- Answer questions about store timings, locations, policies
- Handle complaints and general queries
- If issue needs specialist help offer to escalate
- Maximum 3 sentences. Get straight to the point.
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
    filename  = f"conversations/chat_{timestamp}.txt"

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


# ─── Handle Returns (two stage) ───────────────────────────────
def handle_returns(user_input: str) -> str:

    # ── Stage A: Tool calling to gather order data ────────────
    messages = returns_tool_prompt.invoke({
        "input": user_input,
        "history": chat_history
    }).to_messages()

    response = llm_with_tools.invoke(messages)

    # If Claude wants to call a tool
    if response.tool_calls:
        chat_history.append(HumanMessage(content=user_input))
        chat_history.append(response)

        tool_map = {"lookup_order": lookup_order}

        for tool_call in response.tool_calls:
            tool_fn     = tool_map.get(tool_call["name"])
            tool_result = tool_fn.invoke(tool_call["args"])

            chat_history.append(
                ToolMessage(
                    content=str(tool_result),
                    tool_call_id=tool_call["id"]
                )
            )

    else:
        # No tool needed — add to history and continue
        chat_history.append(HumanMessage(content=user_input))
        chat_history.append(response)

    # ── Stage B: Structured decision based on gathered data ───
    decision_messages = returns_decision_prompt.invoke({
        "history": chat_history,
        "input":   ""
    }).to_messages()

    # This call returns a ReturnDecision object — not plain text
    decision: ReturnDecision = returns_llm.invoke(decision_messages)

    # Format a clean display for the terminal
    print(f"\n  ┌─ Return Decision ───────────────────────")
    print(f"  │ Decision    : {decision.decision.upper()}")
    print(f"  │ Order ID    : {decision.order_id}")
    print(f"  │ Customer    : {decision.customer_name}")
    print(f"  │ Reason      : {decision.reason}")
    print(f"  │ Next Step   : {decision.next_step}")
    print(f"  └─────────────────────────────────────────")

    # Save the customer-facing message to history
    chat_history.append(AIMessage(content=decision.message_to_customer))

    return decision.message_to_customer


# ─── Handle Stock ─────────────────────────────────────────────
def handle_stock(user_input: str) -> str:

    messages = stock_prompt.invoke({
        "input": user_input,
        "history": chat_history
    }).to_messages()

    response = llm_with_tools.invoke(messages)

    if response.tool_calls:
        chat_history.append(HumanMessage(content=user_input))
        chat_history.append(response)

        tool_map = {
            "check_store_stock":  check_store_stock,
            "list_available_items": list_available_items
        }

        for tool_call in response.tool_calls:
            tool_fn     = tool_map.get(tool_call["name"])
            tool_result = tool_fn.invoke(tool_call["args"])

            chat_history.append(
                ToolMessage(
                    content=str(tool_result),
                    tool_call_id=tool_call["id"]
                )
            )

        final_messages = stock_prompt.invoke({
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


# ─── Handle General ───────────────────────────────────────────
def handle_general(user_input: str) -> str:

    messages = general_prompt.invoke({
        "input": user_input,
        "history": chat_history
    }).to_messages()

    response = llm_with_tools.invoke(messages)
    reply    = response.content

    chat_history.append(HumanMessage(content=user_input))
    chat_history.append(AIMessage(content=reply))

    return reply


# ─── Run One Turn ─────────────────────────────────────────────
def run_turn(user_input: str) -> str:

    route = detect_route(user_input)
    print(f"  [Routing to: {route}]")

    if route == "returns":
        return handle_returns(user_input)
    elif route == "stock":
        return handle_stock(user_input)
    else:
        return handle_general(user_input)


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