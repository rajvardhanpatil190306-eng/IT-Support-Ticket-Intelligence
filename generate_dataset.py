import pandas as pd
import random
import os


random.seed(42)


# =====================================================
# TICKET TEMPLATES
# =====================================================

templates = {

    "Network": [
        "My laptop cannot connect to WiFi",
        "Internet connection is not working",
        "VPN connection keeps failing",
        "Network connection is very slow",
        "WiFi keeps disconnecting",
        "Cannot access the company network",
        "Ethernet connection is not working",
        "Unable to connect to office WiFi",
        "Internet stopped working suddenly",
        "Network connection keeps dropping"
    ],

    "Hardware": [
        "Laptop battery is not charging",
        "Keyboard is not working",
        "Mouse is not responding",
        "Laptop screen is flickering",
        "Computer is overheating",
        "Monitor is not displaying anything",
        "Laptop speaker is not working",
        "Hard disk is making strange noises",
        "USB port is not working",
        "Laptop is not turning on"
    ],

    "Software": [
        "Microsoft Word keeps crashing",
        "Excel is not opening",
        "Application keeps crashing",
        "Unable to install software",
        "Windows update is failing",
        "Software installation failed",
        "Application is showing an error",
        "Program is running very slowly",
        "Application stopped responding",
        "Software is not working properly"
    ],

    "Account/Login": [
        "I forgot my password",
        "Unable to login to my account",
        "My account is locked",
        "Password reset is not working",
        "Login credentials are not accepted",
        "Cannot access employee account",
        "Authentication failed",
        "Unable to access my account",
        "Need help changing my password",
        "My login is not working"
    ],

    "Email": [
        "Emails are not being received",
        "Unable to send email",
        "My mailbox is full",
        "Email application is not opening",
        "Emails are going to spam",
        "Cannot access my inbox",
        "Email attachments are not downloading",
        "Email is extremely slow",
        "Email synchronization is failing",
        "Unable to open email attachments"
    ],

    "Printer": [
        "Printer is not working",
        "Unable to print a document",
        "Printer is showing offline",
        "Printer is out of paper",
        "Print quality is poor",
        "Printer is not detected",
        "Network printer cannot be accessed",
        "Printer is printing blank pages",
        "Printer is not responding",
        "Cannot connect to printer"
    ],

    "Security": [
        "I think my computer has a virus",
        "Received a suspicious email",
        "My account may have been hacked",
        "Detected suspicious activity",
        "Computer is showing a security warning",
        "I clicked on a suspicious link",
        "Possible malware detected",
        "I received a phishing email",
        "Someone tried to access my account",
        "Suspicious login detected"
    ],

    "Other": [
        "I need technical assistance",
        "Something is wrong with my computer",
        "I need help with my system",
        "Technical issue with my workstation",
        "I need IT support",
        "My system is behaving strangely",
        "I need help with a technical problem",
        "There is an issue with my workstation",
        "Computer problem needs investigation",
        "I have a technical issue"
    ]
}


# =====================================================
# PRIORITY WORDS
# =====================================================

high_words = [
    "urgent",
    "critical",
    "immediately",
    "important",
    "meeting",
    "client",
    "security",
    "hacked",
    "virus",
    "malware",
    "phishing",
    "cannot login"
]

medium_words = [
    "slow",
    "error",
    "failing",
    "disconnecting",
    "problem",
    "issue",
    "not working"
]


# =====================================================
# GENERATE TICKETS
# =====================================================

records = []

for category, ticket_templates in templates.items():

    for i in range(150):

        base_ticket = random.choice(ticket_templates)

        # Add realistic context
        contexts = [
            "",
            " Please help me resolve this.",
            " This started today.",
            " I need assistance with this issue.",
            " It is affecting my work.",
            " This problem keeps happening.",
            " Please check this as soon as possible.",
            " I have already restarted the system.",
            " The issue has been happening since morning.",
            " I am unable to continue my work."
        ]

        context = random.choice(contexts)

        ticket = base_ticket + context

        # Determine priority
        ticket_lower = ticket.lower()

        if any(word in ticket_lower for word in high_words):
            priority = "High"

        elif any(word in ticket_lower for word in medium_words):
            priority = "Medium"

        else:
            priority = "Low"

        records.append({
            "ticket": ticket,
            "category": category,
            "priority": priority
        })


# =====================================================
# CREATE DATAFRAME
# =====================================================

df = pd.DataFrame(records)

# Shuffle
df = df.sample(
    frac=1,
    random_state=42
).reset_index(drop=True)


# =====================================================
# SAVE
# =====================================================

os.makedirs("data", exist_ok=True)

df.to_csv(
    "data/tickets_1000.csv",
    index=False
)


print("===================================")
print("DATASET GENERATED SUCCESSFULLY")
print("===================================")

print(f"\nTotal tickets: {len(df)}")

print("\nCategory distribution:")
print(df["category"].value_counts())

print("\nPriority distribution:")
print(df["priority"].value_counts())

print("\nSaved to:")
print("data/tickets_1000.csv")