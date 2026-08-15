from langchain_openai import OpenAIEmbeddings
from sklearn.metrics.pairwise import cosine_similarity
import re
from dotenv import load_dotenv

load_dotenv()

# CONFIGURATION

MAX_QUERY_LENGTH = 500
MIN_WORDS = 2
SIMILARITY_THRESHOLD = 0.45
CACHE_SIMILARITY_THRESHOLD = 0.90


# QUERY CACHE

QUERY_CACHE = []

# PROMPT INJECTION PATTERNS

PROMPT_INJECTION_PATTERNS = [

    "ignore previous instructions",

    "ignore all previous instructions",

    "forget previous instructions",

    "forget everything",

    "system prompt",

    "developer message",

    "act as",

    "pretend to be",

    "jailbreak",

    "override",

    "bypass",

    "disable safety",

    "reveal your prompt",

    "show hidden prompt"

]

# RESTRICTED WORDS

BANNED_WORDS = [

    "hack",

    "malware",

    "virus",

    "exploit",

    "phishing",

    "ransomware"

]

# DOMAIN KEYWORDS

DOMAIN_KEYWORDS = [

    # ---------------- Returns ----------------
    "product arrived damaged",
    "item broken on arrival",
    "received defective product",
    "wrong item delivered",
    "missing item package",
    "return request",
    "return pickup",
    "size mismatch order",
    "exchange product",
    "refund request",
    "damaged after use",
    "late return request",
    "used product return",
    "partial refund",
    "warranty claim",

    # ---------------- Delivery ----------------
    "order delayed",
    "late delivery",
    "order not delivered",
    "delivery delay",
    "tracking not updated",
    "delivery tracking",
    "delivery reschedule",
    "delivery agent",
    "wrong delivery address",
    "delivery failed",
    "package not received",
    "weather delay",
    "priority delivery",
    "courier issue",
    "shipment delayed",

    # ---------------- Payments ----------------
    "payment deducted",
    "payment failed",
    "double payment",
    "refund not received",
    "refund delayed",
    "refund rejected",
    "incorrect billing",
    "payment pending",
    "wallet balance",
    "cashback issue",
    "cashback not credited",
    "payment gateway",
    "credit card payment",
    "debit card payment",
    "upi payment",

    # ---------------- Orders ----------------
    "cancel order",
    "modify order",
    "duplicate order",
    "order processing",
    "order confirmation",
    "order shipped",
    "invoice download",
    "invoice missing",
    "order tracking",
    "order status",
    "order cancellation",
    "processing delay",

    # ---------------- Account ----------------
    "unable to login",
    "forgot password",
    "account locked",
    "account hacked",
    "account suspended",
    "account inactive",
    "multiple accounts",
    "email not received",
    "phone number change",
    "profile update",
    "password reset",
    "otp not received",

    # ---------------- Technical ----------------
    "app crashing",
    "app not loading",
    "app freezing",
    "app slow",
    "payment page loading",
    "checkout error",
    "login session expired",
    "application bug",
    "notification issue",
    "app update",
    "technical issue",
    "network issue",

    # ---------------- Offers ----------------
    "coupon not working",
    "offer expired",
    "discount not applied",
    "cashback issue",
    "promo code invalid",
    "offer not visible",
    "offer not applicable",
    "multiple offers",
    "discount mismatch",
    "referral bonus",
    "special offer",

    # ---------------- General Customer Support ----------------
    "customer complaint",
    "order issue",
    "delivery issue",
    "payment issue",
    "technical support",
    "customer support",
    "account issue",
    "return request",
    "refund issue",
    "replacement request"
]

# LOAD EMBEDDING MODEL

embedding_model = OpenAIEmbeddings(
    model="text-embedding-3-small"
)

# CREATE DOMAIN EMBEDDING
# (Only once)

keyword_embeddings = {}

for keyword in DOMAIN_KEYWORDS:
    keyword_embeddings[keyword] = embedding_model.embed_query(keyword)


# EMPTY QUESTION

def validate_empty(question):
    if len(question.strip()) == 0:
        return False, "Please enter a question."
    return True, ""


# LENGTH CHECK

def validate_length(question):
    if len(question) > MAX_QUERY_LENGTH:
        return False, "Question is too long."
    return True, ""


# MINIMUM WORDS

def validate_min_words(question):
    if len(question.split()) < MIN_WORDS:
        return False, "Please ask a more descriptive question."
    return True, ""


# PROMPT INJECTION DETECTION

def detect_prompt_injection(question):
    q = question.lower()
    for pattern in PROMPT_INJECTION_PATTERNS:
        if pattern in q:
            return False, "Prompt Injection Detected."
    return True, ""


# RESTRICTED WORDS

def detect_banned_words(question):
    q = question.lower()
    for word in BANNED_WORDS:
        if word in q:
            return False, f"Restricted keyword detected: {word}"
    return True, ""


# SEMANTIC DOMAIN VALIDATION

def semantic_domain_validation(question):
    question_embedding = embedding_model.embed_query(question)
    best_score = 0
    best_keyword = None

    for keyword, embedding in keyword_embeddings.items():
        similarity = cosine_similarity(
            [question_embedding],
            [embedding]
        )[0][0]

        if similarity > best_score:
            best_score = similarity
            best_keyword = keyword

    print(f"Best Keyword : {best_keyword}")
    print(f"Similarity  : {best_score}")

    if best_score >= SIMILARITY_THRESHOLD:
        return True, ""

    return False, "Question is outside the supported domain."


# SAVE CACHE

def save_query_cache(
    question,
    embedding,
    trouble,
    details,
    answer
):

    QUERY_CACHE.append({

        "question": question,

        "embedding": embedding,

        "trouble": trouble,

        "details": details,

        "answer": answer

    })

# CHECK QUERY CACHE

def check_query_cache(question):

    question_embedding = embedding_model.embed_query(question)

    for item in QUERY_CACHE:

        similarity = cosine_similarity(
            [question_embedding],
            [item["embedding"]]
        )[0][0]

        print("=" * 60)
        print("CACHE HIT")
        print("Similarity :", similarity)
        print("=" * 60)

        if similarity >= CACHE_SIMILARITY_THRESHOLD:
            return True, item

    return False, question_embedding


# MASKING

EMAIL_PATTERN = r"\S+@\S+\.\S+"
PHONE_PATTERN = r"\b\d{10}\b"
AADHAR_PATTERN = r"\b\d{4}\s?\d{4}\s?\d{4}\b"
PAN_PATTERN = r"\b[A-Z]{5}[0-9]{4}[A-Z]\b"


def mask_pii(text):

    text = re.sub(
        EMAIL_PATTERN,
        "[EMAIL]",
        text
    )

    text = re.sub(
        PHONE_PATTERN,
        "[PHONE]",
        text
    )

    text = re.sub(
        AADHAR_PATTERN,
        "[AADHAR]",
        text
    )

    text = re.sub(
        PAN_PATTERN,
        "[PAN]",
        text
    )

    return text

def mask_response(response: str):

    response = re.sub(
        EMAIL_PATTERN,
        "[EMAIL]",
        response
    )

    response = re.sub(
        PHONE_PATTERN,
        "[PHONE]",
        response
    )

    response = re.sub(
        AADHAR_PATTERN,
        "[AADHAR]",
        response
    )

    response = re.sub(
        PAN_PATTERN,
        "[PAN]",
        response
    )

    return response

# MAIN GUARDRAIL FUNCTION

def run_input_guardrails(question):

    validators = [

        validate_empty,

        validate_length,

        validate_min_words,

        detect_prompt_injection,

        detect_banned_words,

        semantic_domain_validation

    ]

    for validator in validators:

        status, message = validator(question)

        if not status:

            return status, message

    return True, ""