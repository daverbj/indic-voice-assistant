"""Example tools the assistant can call. Everything here stays on this machine."""
from datetime import datetime
from zoneinfo import ZoneInfo

from pipecat.adapters.llm.schemas.function_schema import FunctionSchema
from pipecat.services.llm_service import FunctionCallParams

# Demo data. Replace with a query to your own system.
ORDERS = {
    "1001": {"item": "mobile phone", "status": "out for delivery", "expected": "today evening"},
    "1002": {"item": "pressure cooker", "status": "packed", "expected": "in two days"},
}


# Handlers read `params.arguments` because the model sometimes adds arguments a tool does not have.
async def get_current_time(params: FunctionCallParams):
    now = datetime.now(ZoneInfo("Asia/Kolkata"))
    await params.result_callback({"date": now.strftime("%A, %d %B %Y"), "time": now.strftime("%I:%M %p")})


async def check_order_status(params: FunctionCallParams):
    # int() also reads Bengali and Devanagari digits.
    digits = "".join(str(int(c)) for c in str(params.arguments.get("order_id") or "") if c.isdecimal())
    if not digits:
        await params.result_callback({"error": "No order number given. Ask the user for it."})
        return
    await params.result_callback(ORDERS.get(digits) or {"error": f"No order found with number {digits}"})


TOOLS = [
    FunctionSchema(
        name="get_current_time", description="Get the current date and time in India.",
        properties={}, required=[], handler=get_current_time),
    FunctionSchema(
        name="check_order_status", description="Look up the delivery status of a customer's order.",
        properties={"order_id": {"type": "string", "description": "The order number, digits only, for example 1001."}},
        required=["order_id"], handler=check_order_status),
]
