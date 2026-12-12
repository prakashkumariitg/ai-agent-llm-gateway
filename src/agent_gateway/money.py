"""Money formatting for the model and the user. The ledger speaks integer paise; people read rupees."""


def format_inr(paise: int) -> str:
    """12550 -> '₹125.50'; 10000000 -> '₹1,00,000.00' (Indian digit grouping)."""
    sign = "-" if paise < 0 else ""
    rupees, p = divmod(abs(paise), 100)
    digits = str(rupees)
    if len(digits) > 3:
        head, tail = digits[:-3], digits[-3:]
        groups = []
        while len(head) > 2:
            groups.insert(0, head[-2:])
            head = head[:-2]
        if head:
            groups.insert(0, head)
        digits = ",".join(groups) + "," + tail
    return f"{sign}₹{digits}.{p:02d}"
