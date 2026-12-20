"""SupportRoute: reproducible, dependency-free ticket routing experiment.

All text below is fictional, authored for this project. The manually written
holdout is never used to fit the vocabulary, counts or thresholds.
"""
from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LABELS = ["Account access", "Billing", "Delivery", "Product inquiry", "Returns", "Technical issue"]
ALPHA = 1.0
CONFIDENCE_THRESHOLD = 0.65
COVERAGE_THRESHOLD = 0.35

TRAIN = {
"Account access": """
I cannot log in to my account after changing my password
Forgot my password and need a reset link
The password reset email never arrived in my inbox
I am locked out after too many login attempts
Two factor authentication code is not working
I lost my phone and cannot receive the verification code
Please help me update the email address on my account
My old email is no longer accessible so I cannot sign in
The account activation link has expired
I cannot remember my username
Forgot login credentials for my member profile
My account says suspended when I try signing in
How do I change my account password securely
I need to recover my account from an old device
The sign in page keeps saying invalid credentials
My verification SMS does not arrive
I received a security alert about an unfamiliar login
The system does not recognise my registered email
How can I enable two step verification on my profile
My new account needs email verification
I want to close my account permanently
I need to merge two accounts with different email addresses
The authenticator app refuses my one time code
My account was disabled and I cannot access my profile
Please unlock my account; I know the correct password
I keep being signed out and asked to authenticate
The verification link sends me back to the login screen
Cannot sign in with my registered phone number
I updated my phone number and now cannot verify my identity
How do I recover access to my profile
""",
"Billing": """
My card was charged twice for one purchase
I need a copy of my invoice for accounting
Why is there an extra charge on my monthly statement
Please update the payment method for my subscription
My payment was declined even though I have funds
The invoice shows the wrong tax amount
I was billed after cancelling my subscription
How can I download the receipt for order payment
I paid but the transaction is still marked pending
I do not recognise this charge on my bank statement
Can I pay using a different credit card
The discount code was not applied to my total
The amount charged does not match the checkout total
Please correct the billing address on my receipt
I need a GST invoice for my business purchase
Why did my subscription price increase this month
The payment gateway says transaction failed
I want to switch from annual billing to monthly billing
My debit card payment is stuck in processing
You have charged a renewal fee that I did not expect
Can you explain the currency conversion fee
Please send the payment receipt to my email
I need to change the credit card saved for future payments
The invoice is missing our company name
I used a coupon but still paid full price
The checkout shows an unexpected service fee
The bank approved payment but the order status says unpaid
How do I cancel automatic subscription renewal
I need clarification on a line item in the bill
There is a duplicate debit in my payment history
""",
"Delivery": """
Where is my parcel and when will it arrive
The tracking number is not showing any movement
My package was marked delivered but I never received it
Can you change the shipping address before dispatch
The courier missed the delivery attempt yesterday
My order is late and has not been shipped yet
Please give me the estimated delivery date
The parcel arrived at the wrong address
Tracking shows the shipment is stuck at a warehouse
I need to reschedule the delivery for next week
Can I collect my package from the courier office
The shipping status has been unchanged for five days
The courier says my address is incomplete
My parcel was returned to sender without a delivery attempt
Can you ship my order with express delivery
Only one of the two boxes arrived
My package has been in transit for a week
How do I track a shipment without the tracking number
I need to add delivery instructions for the driver
My order dispatch date was postponed
The delivery person never called me
Please investigate a missing shipment
I received someone else's package at my doorstep
The tracking link gives no estimated arrival time
Can the courier leave the parcel at reception
I will not be home when the package arrives
The delivery is scheduled for the wrong day
I want to know if my postal code is serviceable
The parcel is delayed at customs
I have not received the shipping confirmation
""",
"Product inquiry": """
Is this laptop compatible with my monitor
What are the dimensions of this product
Does this item come with a warranty
Is the blue version currently in stock
When will the larger size be available
What materials are used to make this product
Can you explain the difference between the two models
Does this device work with Android phones
What accessories are included in the box
How long does the battery last on a full charge
Can I order a replacement charger separately
Does the product support fast charging
Is this item suitable for outdoor use
What is the maximum weight capacity
Can you provide the technical specifications
Is this available in a smaller size
Does this model include Bluetooth connectivity
Are the replacement parts available
What is the warranty duration for this model
Will the adapter work with European sockets
What colours can I choose from
Does the fabric contain cotton or polyester
Is there a newer model with more storage
What is the difference between the basic and premium versions
Does this keyboard have a backlight
Can this product fit inside a standard backpack
Is the screen resistant to scratches
What safety certifications does the charger have
Does the camera record in high resolution
Can you recommend a compatible accessory
""",
"Returns": """
I want to return an item that does not fit
How do I request a refund for a damaged product
The item arrived broken and I need a replacement
Please send me a prepaid return label
I received the wrong size and want an exchange
The product was defective on arrival; can I return it
When will my refund be credited after returning the item
I changed my mind and want to send the product back
Can you arrange a pickup for my return
The replacement item has not been processed
I need help with the return authorization number
Is there a deadline for returning an unused product
I want to exchange this shirt for a different colour
The box contained the wrong product; I need an exchange
My returned package reached your warehouse but no refund
How much time does a refund normally take
The item does not match the description so I want a refund
Can I return a gift without the original receipt
The return portal says my order is not eligible
Please cancel my return request because I decided to keep it
I need to print the return shipping label
The product stopped working and I want a warranty replacement
Can I exchange a faulty unit instead of receiving money back
I sent the item back but cannot see the refund status
The replacement has another defect; please arrange a return
I need a return pickup at a different address
What is the policy for exchanging unopened items
Please refund the amount for the item I returned
I received a damaged item and do not want to keep it
The wrong variant was sent; how can I replace it
""",
"Technical issue": """
The application crashes whenever I open settings
The screen freezes after clicking the submit button
I see a server error when loading the dashboard
The website is showing a blank white page
My files will not upload through the application
The mobile app stopped responding after the latest update
I cannot download the report because of an unexpected error
The search feature returns an error for every query
The software installation fails halfway through
The app keeps disconnecting from the server
Images are not loading on the web page
The browser displays a timeout whenever I open the tool
The device will not sync data with the mobile app
The new update broke the export feature
Notifications are not appearing inside the application
I found a bug in the dashboard filter
The app closes immediately after launch
My PDF upload fails even though the format is supported
The interface becomes unresponsive when I scroll
An error code appears when I save my settings
The web app does not work in my browser
The video playback feature has no sound
The service returns an internal error message
The app is extremely slow when switching between pages
I cannot connect the device to the software over Bluetooth
The installation wizard reports missing files
The application does not load on my tablet
Exported reports are corrupted and cannot be opened
The API endpoint returns a bad response
My preferences are not saved after restarting the app
"""
}

HOLDOUT = {
"Account access": """
After losing my handset I cannot pass the security challenge to get into my profile
The recovery message has expired; could you issue another password link
I typed the wrong secret several times and now my user account is blocked
My sign-in credentials are correct but the account refuses authentication
I registered with a work email that has since been removed
Can I replace the number that receives my login verification texts
I cannot get past the authentication screen on my new phone
Could you help regain access to a profile I set up years ago
I want to remove my old user profile from your service
The one-time passcode is rejected even when I enter it immediately
""",
"Billing": """
Two identical debits appeared on my credit card for the same checkout
Could you provide a tax receipt addressed to my employer
The subscription renewed at a price different from what was advertised
My payment keeps getting rejected at the checkout stage
The purchase went through at the bank but your records say I owe money
How can I replace the card you use for recurring charges
A promotional voucher was accepted but the payable amount never changed
Please explain why my statement includes a handling charge
The annual plan was charged even though I had turned off renewal
I require an invoice showing the full tax breakdown
""",
"Delivery": """
The courier app claims someone accepted my parcel but nobody was home
The shipment left your warehouse days ago and has not moved
I put the wrong apartment number on the order; it has not gone out yet
Can the driver deliver the box on Saturday rather than Friday
One of three ordered cartons is still missing in transit
The tracking page shows the parcel going back to the sender
The driver left without ringing the bell
Could you tell me when the consignment should reach my city
My postal area appears unsupported; can you confirm shipping coverage
I will be away tomorrow so please postpone the courier visit
""",
"Product inquiry": """
Would this adapter be suitable for a laptop with a USB C port
Do you have the green variant available for purchase
Could you share the measurements and weight of the smaller model
Does the package include a cable or must I buy it separately
I need to compare the standard model with the higher capacity version
How long is the manufacturer's warranty for this device
Can this unit connect wirelessly to an Android tablet
What type of material is the case made from
Is the accessory compatible with last year's model
Does this model have enough storage for a large media library
""",
"Returns": """
The trousers are too tight; can I swap them for a larger pair
The unit I received is cracked and I would prefer my money back
I posted the unwanted item last week and am waiting for my refund
Could you generate a label so I can ship the defective unit back
I no longer need the unopened order and would like to return it
Can you schedule a courier pickup to take back the item
The delivered colour differs from my selection; please exchange it
My refund is still pending although the return was accepted
I received a faulty replacement and need another exchange
What is the last date I can return the merchandise
""",
"Technical issue": """
Clicking download makes the dashboard hang and then the browser closes
A 500 error is displayed whenever I try to save changes
The update installed successfully but now the app will not start
The interface stays empty when I switch to the reports tab
Whenever I attach a document the upload fails without warning
The program is using an unusually long time to load results
My generated spreadsheet cannot be opened because it is corrupted
After restarting the device the app no longer synchronizes records
An unexpected error occurs while playing a video in the browser
The software setup stops with a message about a missing dependency
"""
}

STOP = frozenset("a an the my i me you your to of and or for in on it is are was were be been being as at by with from do does did can could would should please how what when where why want need have has had this that these those not no so but if am after before now then also just very more than about some any all one".split())


def rows(group):
    return [(line.strip(), label) for label in LABELS for line in group[label].strip().splitlines() if line.strip()]


def tokenize(text):
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if len(t) > 1 and t not in STOP]


def fit(items):
    docs = Counter(label for _, label in items)
    counts = {label: Counter() for label in LABELS}
    for text, label in items:
        counts[label].update(tokenize(text))
    vocab = sorted(set().union(*(set(c) for c in counts.values())))
    denominators = {l: sum(counts[l].values()) + ALPHA * len(vocab) for l in LABELS}
    # Store only observed counts; add-one smoothing is used during prediction.
    return {"labels": LABELS, "stop": sorted(STOP), "alpha": ALPHA,
            "confidence_threshold": CONFIDENCE_THRESHOLD, "coverage_threshold": COVERAGE_THRESHOLD,
            "vocab": vocab, "counts": {l: dict(counts[l]) for l in LABELS},
            "denominators": denominators, "prior": {l: docs[l] / len(items) for l in LABELS}}


def predict(model, text):
    tokens = tokenize(text)
    vocab = set(model["vocab"])
    known = [t for t in tokens if t in vocab]
    scores = [math.log(model["prior"][l]) + sum(math.log((model["counts"][l].get(t, 0) + model["alpha"]) / model["denominators"][l]) for t in known) for l in LABELS]
    mx = max(scores)
    exps = [math.exp(s-mx) for s in scores]
    probabilities = [e/sum(exps) for e in exps]
    best = max(range(len(LABELS)), key=probabilities.__getitem__)
    coverage = len(known)/len(tokens) if tokens else 0
    review = not known or coverage < model["coverage_threshold"] or probabilities[best] < model["confidence_threshold"]
    return {"label": LABELS[best], "probabilities": probabilities, "confidence": probabilities[best],
            "coverage": coverage, "review": bool(review)}


def evaluate(model, samples):
    matrix = [[0]*len(LABELS) for _ in LABELS]
    accepted = correct_accepted = correct = 0
    for text, actual in samples:
        result = predict(model, text)
        hit = result["label"] == actual
        correct += hit
        matrix[LABELS.index(actual)][LABELS.index(result["label"])] += 1
        if not result["review"]:
            accepted += 1
            correct_accepted += hit
    by_class = []
    for i, label in enumerate(LABELS):
        tp = matrix[i][i]
        actual = sum(matrix[i])
        pred = sum(row[i] for row in matrix)
        p, r = tp/pred if pred else 0, tp/actual if actual else 0
        by_class.append({"label": label, "precision": p, "recall": r, "f1": 2*p*r/(p+r) if p+r else 0, "support": actual})
    return {"train_count": len(rows(TRAIN)), "holdout_count": len(samples),
            "accuracy": correct/len(samples), "macro_f1": sum(c["f1"] for c in by_class)/len(LABELS),
            "majority_baseline": max(Counter(l for _,l in samples).values())/len(samples),
            "accepted": accepted, "accepted_accuracy": correct_accepted/accepted if accepted else None,
            "review_count": len(samples)-accepted, "confusion": matrix, "by_class": by_class}


def checks(model, train, holdout):
    assert len(train) == 180 and len(holdout) == 60
    assert not ({t.casefold() for t,_ in train} & {t.casefold() for t,_ in holdout})
    assert len({t.casefold() for t,_ in train+holdout}) == len(train)+len(holdout)
    assert sum(evaluate(model, holdout)["confusion"][0]) == 10
    for ticket, _ in train + holdout:
        result = predict(model, ticket)
        assert math.isclose(sum(result["probabilities"]), 1, abs_tol=1e-10)
        assert 0 <= result["coverage"] <= 1
    for ticket in ("", "!!!", "quasar zeppelin xyzxyz", "help"):
        assert predict(model, ticket)["review"], ticket
    for ticket, label in [
        ("I forgot my password and cannot log in", "Account access"),
        ("I was charged twice on my card", "Billing"),
        ("The courier says my parcel is delayed", "Delivery"),
        ("What dimensions and colours are available", "Product inquiry"),
        ("I need a replacement and a return label", "Returns"),
        ("The app crashes with a server error", "Technical issue"),
    ]:
        assert predict(model, ticket)["label"] == label, ticket
    print("PASS: disjoint corpus, normalized scores, abstention, six routing smoke tests")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Run invariant and smoke tests")
    parser.add_argument("--ticket", help="Classify one sample ticket")
    args = parser.parse_args()
    train, holdout = rows(TRAIN), rows(HOLDOUT)
    model = fit(train)
    metrics = evaluate(model, holdout)
    if args.check:
        checks(model, train, holdout)
    if args.ticket:
        print(json.dumps(predict(model, args.ticket), indent=2))
    else:
        print(json.dumps(metrics, indent=2))
    (ROOT/"evaluation.json").write_text(json.dumps(metrics, indent=2)+"\n", encoding="utf-8")
    # Static browser demo contains its model and metrics, with no external calls.
    template = (ROOT/"demo_template.html").read_text(encoding="utf-8")
    payload = json.dumps({"model": model, "metrics": metrics}, separators=(",", ":"), ensure_ascii=True)
    (ROOT/"index.html").write_text(template.replace("__MODEL_PAYLOAD__",payload),encoding="utf-8")


if __name__ == "__main__":
    main()
