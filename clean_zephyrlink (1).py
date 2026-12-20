"""
Zephyrlink customer data cleaning
Run: python clean_zephyrlink.py
Input: zephyrlink_customers_raw.csv (kept unchanged)
Outputs: zephyrlink_customers_clean.csv, cleaning_log.csv, validation_summary.txt
"""
import pandas as pd
import numpy as np

RAW_FILE = "zephyrlink_customers_raw.csv"
CLEAN_FILE = "zephyrlink_customers_clean.csv"
EXPORT_DATE = pd.Timestamp("2026-11-30")

def parse_date(value):
    value = str(value).strip()
    if not value:
        return pd.NaT
    for fmt in ("%Y-%m-%d", "%d/%m/%Y", "%b %d, %Y", "%d-%m-%Y"):
        try:
            return pd.to_datetime(value, format=fmt)
        except (ValueError, TypeError):
            pass
    return pd.NaT

def money(value):
    value = str(value).strip()
    if not value:
        return np.nan
    value = value.replace("Rs.", "").replace("INR", "").replace("₹", "").replace(",", "").strip()
    try:
        return float(value)
    except ValueError:
        return np.nan

def main():
    raw = pd.read_csv(RAW_FILE, dtype=str, keep_default_na=False)
    raw_rows = len(raw)
    rename = {
        "Customer ID":"CustomerID", "signup_date":"SignupDate", "City ":"City",
        "STATE":"State", "gender":"Gender", "Age Band":"AgeBand", "plan":"Plan",
        "Contract Type":"ContractType", "payment_method":"PaymentMethod",
        "Paperless Billing":"PaperlessBilling", "Monthly Charges":"MonthlyChargeINR",
        "TotalCharges":"TotalChargesINR", "tenure (months)":"TenureMonths",
        "Support Tickets (90d)":"SupportTickets90d", "Avg Monthly Data GB":"AvgMonthlyDataGB",
        "Streaming Add-on":"StreamingAddOn", "Churn":"Churned", "Churn Date":"ChurnDate"
    }
    df = raw.rename(columns=rename).copy()
    log = []
    def record(problem, columns, method, count, action, reason):
        log.append({"Problem":problem, "Column(s)":columns, "How found":method,
                    "Rows affected":int(count), "Action":action, "Reason":reason})

    # Exact copies first
    exact = int(df.duplicated().sum())
    df = df.drop_duplicates(keep="first").copy()
    record("Exact duplicate rows", "All", "Full-row duplicate check", exact,
           "Removed duplicate copies; retained first occurrence",
           "An identical account row must not be counted twice.")

    # Parse dates; the source uses day-first slash/dash dates.
    df["SignupDate"] = df["SignupDate"].map(parse_date)
    df["ChurnDate"] = df["ChurnDate"].map(parse_date)

    # Trim and standardise text.
    text_cols = ["City","State","Gender","AgeBand","Plan","ContractType","PaymentMethod",
                 "PaperlessBilling","StreamingAddOn","Churned"]
    for col in text_cols:
        df[col] = df[col].astype(str).str.strip().replace("", np.nan)

    city_map = {"Bangalore":"Bengaluru","Calcutta":"Kolkata","Gurgaon":"Gurugram",
                "Cochin":"Kochi","Mysore":"Mysuru","Mangalore":"Mangaluru",
                "Trivandrum":"Thiruvananthapuram","Vizag":"Visakhapatnam"}
    df["City"] = df["City"].str.title().replace(city_map)
    state_map = {"MH":"Maharashtra","GJ":"Gujarat","KA":"Karnataka","TN":"Tamil Nadu",
                 "TS":"Telangana","UP":"Uttar Pradesh","WB":"West Bengal","DL":"Delhi",
                 "HR":"Haryana","KL":"Kerala"}
    df["State"] = df["State"].replace(state_map)
    contract_map = {"month to month":"Month-to-month","monthly":"Month-to-month",
                    "month-to-month":"Month-to-month","1 year":"One year",
                    "one year":"One year","2 yr":"Two year","two year":"Two year"}
    df["ContractType"] = df["ContractType"].str.lower().replace(contract_map)
    payment_map = {"upi autopay":"UPI AutoPay","credit card":"Credit card",
                   "netbanking":"Net banking","net banking":"Net banking",
                   "cash":"Cash at store","cash at store":"Cash at store"}
    df["PaymentMethod"] = df["PaymentMethod"].str.lower().replace(payment_map)
    df["Gender"] = df["Gender"].replace({"F":"Female","M":"Male"})
    yes_no = {"Yes":"Yes","No":"No","Y":"Yes","N":"No","1":"Yes","0":"No"}
    for col in ["PaperlessBilling","StreamingAddOn","Churned"]:
        df[col] = df[col].replace(yes_no)

    # Convert numbers and currency.
    df["MonthlyChargeINR"] = df["MonthlyChargeINR"].map(money)
    df["TotalChargesINR"] = df["TotalChargesINR"].map(money)
    for col in ["TenureMonths","SupportTickets90d","AvgMonthlyDataGB"]:
        df[col] = pd.to_numeric(df[col].astype(str).str.strip().replace("", np.nan), errors="coerce")

    # Resolve remaining repeated IDs. Prefer populated support tickets and a contract
    # type that agrees with a discounted price; ties retain the first row.
    prices = {"Basic 40":499,"Standard 100":699,"Standard 150 + OTT":899,
              "Premium 300":1099,"Premium 500 + OTT":1399,"Ultra 1 Gbps":1999}
    def possible_charges(row):
        base = prices.get(row["Plan"], np.nan)
        if pd.isna(base):
            return []
        extra = 149 if row["StreamingAddOn"] == "Yes" and "OTT" not in row["Plan"] else 0
        discounts = [0] if row["ContractType"] == "Month-to-month" else [0,50,100]
        return sorted(set(base-d+extra for d in discounts))
    duplicate_ids = df.loc[df["CustomerID"].duplicated(False), "CustomerID"].unique()
    removed_conflicts = 0
    for customer_id in duplicate_ids:
        group = df[df["CustomerID"] == customer_id]
        scores = []
        for _, row in group.iterrows():
            score = 2 if pd.notna(row["SupportTickets90d"]) else 0
            options = possible_charges(row)
            charge = row["MonthlyChargeINR"]
            if options and pd.notna(charge):
                discounted = charge < max(options)-0.5
                if discounted and row["ContractType"] in ("One year","Two year"):
                    score += 1
                elif not discounted and row["ContractType"] == "Month-to-month":
                    score += 1
            scores.append(score)
        keep_index = group.index[int(np.argmax(scores))]
        drop_index = [idx for idx in group.index if idx != keep_index]
        removed_conflicts += len(drop_index)
        df = df.drop(index=drop_index)
    record("Repeated CustomerID with differing values", "CustomerID and differing fields",
           "Grouped keys after exact-copy removal; compared completeness and plan-price/contract evidence",
           removed_conflicts,
           "Kept one row per CustomerID; preferred non-missing support tickets and contract evidence; ties kept first",
           "The key must be unique; unresolved ties use the first occurrence.")

    # Impute expected zero total for new customers.
    zero_total = df["TenureMonths"].eq(0) & df["TotalChargesINR"].isna()
    df.loc[zero_total, "TotalChargesINR"] = 0.0
    record("Expected TotalChargesINR blanks for new customers", "TotalChargesINR",
           "TenureMonths = 0 and total blank", zero_total.sum(), "Set total to 0",
           "New customers have not yet been billed.")

    # Fill monthly charges where a billed total supports an allowed price.
    usable = df["TotalChargesINR"].notna() & df["TenureMonths"].gt(0)
    gap = usable & df["MonthlyChargeINR"].isna()
    for idx, row in df.loc[gap].iterrows():
        estimate = row["TotalChargesINR"] / row["TenureMonths"]
        options = possible_charges(row)
        candidates = [p for p in options if p >= estimate - 0.5]
        if options:
            df.at[idx, "MonthlyChargeINR"] = candidates[0] if candidates else options[-1]
    df["MonthlyChargeFilled"] = np.where(gap, "Yes", "No")
    record("Missing MonthlyChargeINR imputed", "MonthlyChargeINR",
           "TotalChargesINR / TenureMonths and allowed plan prices", gap.sum(),
           "Filled from lowest allowed charge not below estimate; added MonthlyChargeFilled",
           "The guide says total/tenure is within about 3% below the true charge.")

    # Values without a sound basis remain blank.
    for col in ["Gender","AgeBand","SupportTickets90d"]:
        record("Unknown values retained as blank", col, "Missing-value profile",
               df[col].isna().sum(), "Kept blank",
               "No reliable source supports guessing customer attributes.")
    record("MonthlyChargeINR not safely imputable", "MonthlyChargeINR",
           "Blank with no billed total/zero tenure", df["MonthlyChargeINR"].isna().sum(),
           "Kept blank; MonthlyChargeFilled = No",
           "Contract discount is unknown for some new customers.")
    record("TotalChargesINR unknown", "TotalChargesINR", "Missing-value profile",
           df["TotalChargesINR"].isna().sum(), "Kept blank",
           "No reliable source supports estimating the billing amount.")

    # Recompute impossible tenure values from dates.
    end = EXPORT_DATE
    last = df["ChurnDate"].fillna(end)
    start = df["SignupDate"]
    months = ((last.dt.year-start.dt.year)*12 + (last.dt.month-start.dt.month)
              - (last.dt.day < start.dt.day).astype("Int64"))
    valid_tenure = df["TenureMonths"].between(0,47)
    fix_tenure = (~valid_tenure) & start.notna() & months.notna()
    df.loc[fix_tenure, "TenureMonths"] = months[fix_tenure].astype(float)
    record("Impossible TenureMonths", "TenureMonths", "Range check; recalculated from signup/churn dates",
           fix_tenure.sum(), "Replaced invalid values with date-derived whole months",
           "Tenure must be 0–47 and is defined by the dates.")

    # Fix only exact 100x plan-price errors.
    fix_charge = 0
    for idx, row in df[df["MonthlyChargeINR"] > 2148].iterrows():
        options = possible_charges(row)
        if any(abs(row["MonthlyChargeINR"]/100-p) < 0.01 for p in options):
            df.at[idx, "MonthlyChargeINR"] = row["MonthlyChargeINR"]/100
            fix_charge += 1
    record("Monthly charge 100x error", "MonthlyChargeINR", "Values above 2,148 checked against plan prices",
           fix_charge, "Divided exact 100x plan charges by 100",
           "Corrected only when result exactly matched a valid plan charge.")

    # Impossible data usage: blank and flag, never guess.
    impossible_data = df["AvgMonthlyDataGB"] > 1400
    df["AvgMonthlyDataFlag"] = np.where(impossible_data, "Review: impossible value blanked", "")
    df.loc[impossible_data, "AvgMonthlyDataGB"] = np.nan
    record("Impossible average monthly data", "AvgMonthlyDataGB", "Range check above 1,400 GB",
           impossible_data.sum(), "Set blank and added AvgMonthlyDataFlag",
           "No other column establishes a correct replacement.")

    # Two source records have churn/date disagreement; preserve source and flag.
    mismatch = df["Churned"].eq("Yes") != df["ChurnDate"].notna()
    df["ChurnDateStatusFlag"] = np.where(mismatch, "Review: Churned/ChurnDate mismatch", "")
    record("Churned and ChurnDate mismatch", "Churned, ChurnDate",
           "Compared churn status with presence of churn date", mismatch.sum(),
           "Retained source values and flagged for review",
           "Avoided an unsupported change where the source fields disagree.")

    df["DateValidationFlag"] = np.where(
        df["SignupDate"].isna() | (df["ChurnDate"].notna() & (df["ChurnDate"] < df["SignupDate"])),
        "Review: invalid date or chronology", "")
    for col in ["SignupDate","ChurnDate"]:
        df[col] = df[col].dt.strftime("%Y-%m-%d").fillna("")

    columns = list(rename.values()) + ["MonthlyChargeFilled","AvgMonthlyDataFlag",
                                        "ChurnDateStatusFlag","DateValidationFlag"]
    df = df[columns].sort_values("CustomerID").reset_index(drop=True)
    df.to_csv(CLEAN_FILE, index=False, encoding="utf-8-sig")
    pd.DataFrame(log).to_csv("cleaning_log.csv", index=False)

    with open("validation_summary.txt", "w", encoding="utf-8") as f:
        f.write(f"Rows before cleaning: {raw_rows}\\n")
        f.write(f"Exact duplicate rows removed: {exact}\\n")
        f.write(f"Additional repeated-ID rows removed: {removed_conflicts}\\n")
        f.write(f"Rows after cleaning: {len(df)}\\n")
        f.write(f"CustomerID unique: {df['CustomerID'].is_unique}\\n")
        f.write(f"Tenure range: {df['TenureMonths'].min()} to {df['TenureMonths'].max()}\\n")
        f.write(f"MonthlyChargeINR range: {df['MonthlyChargeINR'].min()} to {df['MonthlyChargeINR'].max()}\\n")
        f.write(f"Rows flagged for churn/date mismatch: {mismatch.sum()}\\n")
        f.write(f"Rows flagged for impossible average data: {impossible_data.sum()}\\n")
    print("Finished. Rows:", raw_rows, "->", len(df), "| unique CustomerID:", df["CustomerID"].is_unique)

if __name__ == "__main__":
    main()
