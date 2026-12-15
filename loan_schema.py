"""Shared feature and category definitions for training and serving."""

MODEL_FEATURES = (
    "Age",
    "Income",
    "CreditScore",
    "MonthsEmployed",
    "NumCreditLines",
    "LoanTerm",
    "Education",
    "EmploymentType",
    "MaritalStatus",
    "HasMortgage",
    "HasDependents",
    "LoanPurpose",
    "HasCoSigner",
)

TARGET_COLUMN = "LoanAmount"

NUMERIC_LIMITS = {
    "NumCreditLines": (1, 4, "Number of Credit Lines"),
    "CreditScore": (300, 850, "Credit Score"),
    "Age": (18, 99, "Age"),
    "Income": (15000, 150000, "Income"),
    "MonthsEmployed": (0, 120, "Months Employed"),
    "LoanTerm": (12, 60, "Loan Term"),
}

CATEGORY_ENCODINGS = {
    "Education": {
        "Bachelor's": 0,
        "Master's": 1,
        "High School": 2,
        "PhD": 3,
    },
    "EmploymentType": {
        "Full-time": 0,
        "Unemployed": 1,
        "Self-employed": 2,
        "Part-time": 3,
    },
    "MaritalStatus": {
        "Divorced": 0,
        "Married": 1,
        "Single": 2,
    },
    "HasMortgage": {"Yes": 0, "No": 1},
    "HasDependents": {"Yes": 0, "No": 1},
    "LoanPurpose": {
        "Other": 0,
        "Auto": 1,
        "Business": 2,
        "Home": 3,
        "Education": 4,
    },
    "HasCoSigner": {"Yes": 0, "No": 1},
}
