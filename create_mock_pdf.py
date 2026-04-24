from fpdf import FPDF
import os

def create_mock_pdf(output_path="support_manual.pdf"):
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Arial", size=12)
    
    content = """
    ACME Corp Customer Support Manual
    
    1. Return Policy
    Customers can return products within 30 days of purchase. The product must be in its original packaging and unused. To initiate a return, customers should email support@acmecorp.com with their order number. Refunds will be processed within 5-7 business days after we receive the returned item.
    
    2. Shipping Information
    We offer standard and expedited shipping. Standard shipping takes 3-5 business days and is free for orders over $50. Expedited shipping takes 1-2 business days and costs $15. International shipping is available but delivery times vary by destination.
    
    3. Product Warranty
    All ACME electronics come with a 1-year limited warranty covering manufacturing defects. Physical damage, liquid damage, and unauthorized modifications void the warranty. For warranty claims, customers must provide proof of purchase.
    
    4. Account Management
    To reset a password, users should click the 'Forgot Password' link on the login page. An email with a reset link will be sent. For changing the email address associated with an account, the user must contact support directly.
    
    5. Escalation Procedure
    If a customer is extremely dissatisfied, requests a manager, or uses aggressive language, the automated system MUST escalate the ticket to a human agent immediately. Technical issues that involve server downtime or data loss should also be escalated.
    """
    
    for line in content.split('\n'):
        pdf.multi_cell(0, 10, txt=line.strip())
        
    pdf.output(output_path)
    print(f"Created {output_path}")

if __name__ == "__main__":
    create_mock_pdf()
