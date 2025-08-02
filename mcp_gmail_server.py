#!/usr/bin/env python3
"""
MCP Gmail Server - Customer Support Email Operations
===================================================

A Model Context Protocol (MCP) server providing Gmail integration for customer support operations.
This server enables AI agents to send emails, search email history, and manage customer communications
with automatic markdown conversion for better AI comprehension.

Key Features:
- Send professional customer support emails with templates
- Search email history for customer context and patterns
- Retrieve email threads with full conversation history
- Mark emails as handled with custom status labels
- Convert HTML emails to markdown for AI processing
- Hybrid authentication (OAuth tokens + Service Account fallback)

MCP Tools Provided:
- send_email: Send customer support emails with professional formatting
- search_emails: Search Gmail for customer history and patterns
- get_email_thread: Retrieve complete email conversation threads
- mark_email_handled: Update email status with custom labels

MCP Resources Provided:
- email://recent/{count}: Get recent emails for context
- email://thread/{thread_id}: Get email thread as markdown
- email://templates: Get professional email response templates

MCP Prompts Provided:
- customer_response_template: Generate professional customer responses
- escalation_email_template: Generate escalation notifications
- follow_up_template: Generate follow-up email templates

Environment Variables Required:
- PORT: Server port (default: 8001)
- GMAIL_TOKEN_JSON: OAuth token JSON string for persistent Gmail access
- GOOGLE_SERVICE_ACCOUNT_JSON: Service account JSON for fallback authentication
- LANGSMITH_API_KEY: (Optional) LangSmith API key for tracing
- LANGSMITH_PROJECT: (Optional) LangSmith project name
- LANGSMITH_ENDPOINT: (Optional) LangSmith endpoint URL

Authentication Strategy:
1. Priority 1: Use OAuth token (GMAIL_TOKEN_JSON) for persistent consumer access
2. Priority 2: Fallback to Service Account (GOOGLE_SERVICE_ACCOUNT_JSON) for cloud deployment

Usage:
    python mcp_gmail_server.py

Deployment:
    Render Cloud Platform (Port 8001)
    Requires Gmail API enabled and proper authentication configured

Author: Multi-Agent Customer Support System
Version: 2.0.0
"""

# Standard library imports
import base64
import os
import re
import json
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from datetime import datetime
from typing import Dict, Any, List, Optional
from dataclasses import dataclass

# Third-party imports
from pydantic import BaseModel, Field
import html2text

# MCP SDK imports
from mcp.server.fastmcp import FastMCP, Context
from mcp.server.fastmcp.prompts import base

# Google API imports
from google.oauth2 import service_account
from google.oauth2.credentials import Credentials
from google.auth.transport.requests import Request
from googleapiclient.discovery import build

from dotenv import load_dotenv

load_dotenv()

# =============================================================================
# MCP SERVER INITIALIZATION
# =============================================================================
# Initialize FastMCP server for Gmail operations with proper lifespan management

mcp_gmail = FastMCP("Gmail Customer Support Server")

# =============================================================================
# GMAIL API CONFIGURATION
# =============================================================================
# Gmail API scopes and configuration for customer support operations

# Gmail API scopes - modify permission allows sending, reading, and labeling emails
GMAIL_SCOPES = ['https://www.googleapis.com/auth/gmail.modify']

# =============================================================================
# STRUCTURED DATA MODELS
# =============================================================================
# Pydantic models for type-safe email data handling and API responses

class EmailData(BaseModel):
    """
    Structured email data model for individual email messages.
    
    This model represents a single email message with all relevant metadata
    converted to a format that's easy for AI agents to process and understand.
    HTML content is automatically converted to markdown for better comprehension.
    
    Attributes:
        id (str): Unique Gmail message ID
        thread_id (str): Gmail thread ID (groups related emails)
        subject (str): Email subject line
        sender (str): Sender's email address (From header)
        recipient (str): Recipient's email address (To header)
        date (str): Email date and time (Date header)
        body_markdown (str): Email body converted to markdown format
        snippet (str): Gmail's auto-generated preview snippet
        labels (List[str]): Gmail labels applied to the email
    """
    id: str = Field(description="Email message ID")
    thread_id: str = Field(description="Email thread ID")
    subject: str = Field(description="Email subject")
    sender: str = Field(description="Sender email address")
    recipient: str = Field(description="Recipient email address")
    date: str = Field(description="Email date")
    body_markdown: str = Field(description="Email body in markdown format")
    snippet: str = Field(description="Email snippet preview")
    labels: List[str] = Field(description="Gmail labels")

class EmailThread(BaseModel):
    """
    Email thread containing multiple related messages.
    
    Represents a complete email conversation thread with all messages,
    participants, and metadata. Useful for understanding the full context
    of customer interactions and conversation history.
    
    Attributes:
        thread_id (str): Unique Gmail thread ID
        subject (str): Thread subject (usually from first message)
        messages (List[EmailData]): All messages in the thread, chronologically ordered
        participant_count (int): Number of unique participants in the thread
        message_count (int): Total number of messages in the thread
    """
    thread_id: str = Field(description="Thread ID")
    subject: str = Field(description="Thread subject")
    messages: List[EmailData] = Field(description="Messages in thread")
    participant_count: int = Field(description="Number of participants")
    message_count: int = Field(description="Number of messages")

class EmailSendResult(BaseModel):
    """
    Result of an email send operation.
    
    Contains all relevant information about a successfully sent email,
    including identifiers for tracking and follow-up operations.
    
    Attributes:
        status (str): Send operation status ('sent', 'failed', etc.)
        message_id (str): Unique ID of the sent message
        thread_id (str): Thread ID (for replies) or new thread ID
        to (str): Recipient email address
        subject (str): Email subject that was sent
        sent_at (str): ISO timestamp when the email was sent
    """
    status: str = Field(description="Send status")
    message_id: str = Field(description="Sent message ID")
    thread_id: str = Field(description="Thread ID")
    to: str = Field(description="Recipient email")
    subject: str = Field(description="Email subject")
    sent_at: str = Field(description="Send timestamp")

# =============================================================================
# GMAIL SERVICE CLASS
# =============================================================================
# Core Gmail service class handling authentication and email operations

class GmailService:
    """
    Gmail service class for customer support email operations.
    
    Handles Gmail API authentication, email processing, and markdown conversion.
    Supports hybrid authentication with OAuth tokens and Service Account fallback.
    
    Features:
    - Hybrid authentication (OAuth + Service Account)
    - HTML to markdown conversion for AI processing
    - Email body extraction and formatting
    - Header parsing and metadata extraction
    
    Attributes:
        SCOPES (List[str]): Gmail API scopes required
        service: Authenticated Gmail API service instance
        html_converter: HTML to markdown converter with AI-friendly settings
    """
    
    def __init__(self):
        """
        Initialize Gmail service with authentication and HTML converter.
        
        Sets up:
        - Gmail API scopes for modify permissions
        - HTML to markdown converter optimized for AI processing
        - Authenticated Gmail service instance
        
        Raises:
            ValueError: If authentication fails or required credentials are missing
        """
        # Gmail API scopes - modify allows send, read, and label operations
        self.SCOPES = ['https://www.googleapis.com/auth/gmail.modify']
        self.service = None
        
        # Configure HTML to markdown converter for AI-friendly output
        self.html_converter = html2text.HTML2Text()
        self.html_converter.ignore_links = True    # Remove link clutter
        self.html_converter.ignore_images = True   # Remove image references
        
        # Initialize authenticated Gmail service
        self.service = self.get_gmail_service()
    
    def get_gmail_service(self):
        """
        Get authenticated Gmail service using hybrid authentication strategy.
        
        Implements a two-tier authentication approach:
        1. Priority 1: OAuth token (GMAIL_TOKEN_JSON) for persistent consumer Gmail access
        2. Priority 2: Service Account (GOOGLE_SERVICE_ACCOUNT_JSON) for cloud deployment
        
        The OAuth token approach is preferred for consumer Gmail accounts as it provides
        persistent access without manual intervention. Service Account is used as fallback
        for organizational accounts or cloud deployment scenarios.
        
        Environment Variables Used:
        - GMAIL_TOKEN_JSON: OAuth token JSON string for consumer Gmail access
        - GOOGLE_SERVICE_ACCOUNT_JSON: Service account JSON for organizational access
        
        Returns:
            googleapiclient.discovery.Resource: Authenticated Gmail API service
            
        Raises:
            ValueError: If neither authentication method is available or valid
            Exception: If Gmail API service creation fails
        """
        try:
            # Priority 1: Try OAuth token JSON (for persistent consumer Gmail access)
            gmail_token_json = os.getenv('GMAIL_TOKEN_JSON')
            if gmail_token_json:
                print("🔑 Using OAuth token from GMAIL_TOKEN_JSON")
                
                try:
                    # Parse token JSON
                    token_data = json.loads(gmail_token_json)
                    creds = Credentials.from_authorized_user_info(token_data, GMAIL_SCOPES)
                    
                    # Refresh if expired
                    if creds and creds.expired and creds.refresh_token:
                        creds.refresh(Request())
                        print("🔄 OAuth token refreshed")
                        # Note: In production, refreshed token would need to be saved back to env var
                        # For now, we'll use the refreshed token for this session
                    
                    if creds and creds.valid:
                        service = build('gmail', 'v1', credentials=creds)
                        print("✅ Gmail service authenticated with OAuth token")
                        return service
                    else:
                        print("⚠️  OAuth token invalid, falling back to service account")
                        
                except json.JSONDecodeError as e:
                    print(f"⚠️  Invalid GMAIL_TOKEN_JSON format: {e}, falling back to service account")
            
            # Priority 2: Fallback to service account (for non-consumer scenarios)
            credentials_json = os.getenv('GOOGLE_SERVICE_ACCOUNT_JSON')
            if not credentials_json:
                raise ValueError("Neither GMAIL_TOKEN_JSON nor GOOGLE_SERVICE_ACCOUNT_JSON environment variable set")
            
            print("🔑 Using service account authentication")
            credentials_info = json.loads(credentials_json)
            credentials = service_account.Credentials.from_service_account_info(
                credentials_info,
                scopes=GMAIL_SCOPES
            )
            
            service = build('gmail', 'v1', credentials=credentials)
            print("✅ Gmail service authenticated with service account")
            return service
            
        except json.JSONDecodeError as e:
            raise ValueError(f"Invalid JSON in GOOGLE_SERVICE_ACCOUNT_JSON: {e}")
        except Exception as e:
            raise Exception(f"Gmail authentication failed: {e}")
    
    def _extract_email_body(self, payload):
        """
        Extract email body from Gmail payload and convert to markdown.
        
        Processes Gmail message payload to extract the email body content,
        handling both plain text and HTML formats. HTML content is converted
        to markdown for better AI comprehension and processing.
        
        Args:
            payload (dict): Gmail message payload from API response
            
        Returns:
            str: Email body content in markdown format
            
        Note:
            - Prioritizes plain text content when available
            - Converts HTML to markdown using html2text library
            - Handles multipart messages and nested structures
            - Returns empty string if no body content found
        """
        body = ""
        
        if 'parts' in payload:
            for part in payload['parts']:
                if part['mimeType'] == 'text/plain':
                    data = part['body']['data']
                    body = base64.urlsafe_b64decode(data).decode('utf-8')
                    break
                elif part['mimeType'] == 'text/html':
                    data = part['body']['data']
                    html_body = base64.urlsafe_b64decode(data).decode('utf-8')
                    body = self.html_converter.handle(html_body)
                    break
        else:
            if payload['mimeType'] == 'text/plain':
                data = payload['body']['data']
                body = base64.urlsafe_b64decode(data).decode('utf-8')
            elif payload['mimeType'] == 'text/html':
                data = payload['body']['data']
                html_body = base64.urlsafe_b64decode(data).decode('utf-8')
                body = self.html_converter.handle(html_body)
        
        return body.strip()
    
    def _extract_headers(self, headers_list):
        """
        Extract email headers from Gmail API response into a dictionary.
        
        Converts the Gmail API headers list format into a more convenient
        dictionary format for easy access to common email headers.
        
        Args:
            headers_list (List[dict]): List of header objects from Gmail API
                Each object has 'name' and 'value' keys
                
        Returns:
            Dict[str, str]: Dictionary mapping header names to values
                Common headers: 'From', 'To', 'Subject', 'Date', 'Message-ID'
                
        Example:
            headers = self._extract_headers(message['payload']['headers'])
            sender = headers.get('From', 'Unknown')
            subject = headers.get('Subject', 'No Subject')
        """
        return {h['name']: h['value'] for h in headers_list}

# Initialize Gmail service
gmail_service = GmailService()

# =============================================================================
# MCP TOOLS - EMAIL OPERATIONS
# =============================================================================
# FastMCP tools for email operations accessible by AI agents

@mcp_gmail.tool()
async def send_email(to: str, subject: str, body: str, cc: Optional[str] = None) -> EmailSendResult:
    """
    Send customer support email with professional formatting.
    
    Sends a professional email to customers with proper formatting and tracking.
    Automatically handles MIME encoding, threading, and response tracking.
    
    Args:
        to (str): Recipient email address
        subject (str): Email subject line
        body (str): Email body content (plain text or markdown)
        cc (Optional[str]): CC email address (optional)
        
    Returns:
        EmailSendResult: Send operation result with message ID and status
        
    Example:
        result = await send_email(
            to="customer@example.com",
            subject="Support Request Response",
            body="Thank you for contacting us. Here's the solution..."
        )
    """
    try:
        # Get sender email
        profile = gmail_service.service.users().getProfile(userId='me').execute()
        sender_email = profile.get('emailAddress')
        
        # Create message
        message = MIMEMultipart()
        message['To'] = to
        message['Subject'] = subject
        message['From'] = sender_email
        if cc:
            message['Cc'] = cc
        
        message.attach(MIMEText(body, 'plain', 'utf-8'))
        
        # Encode and send
        raw_message = base64.urlsafe_b64encode(message.as_bytes()).decode('utf-8')
        send_result = gmail_service.service.users().messages().send(
            userId='me',
            body={'raw': raw_message}
        ).execute()
        
        return EmailSendResult(
            status="success",
            message_id=send_result['id'],
            thread_id=send_result.get('threadId', ''),
            to=to,
            subject=subject,
            sent_at=datetime.now().isoformat()
        )
    
    except Exception as e:
        return EmailSendResult(
            status="error",
            message_id="",
            thread_id="",
            to=to,
            subject=subject,
            sent_at=datetime.now().isoformat()
        )

@mcp_gmail.tool()
async def search_emails(query: str, max_results: int = 10) -> List[EmailData]:
    """
    Search emails and return structured data with markdown content.
    
    Searches Gmail using Gmail's powerful query syntax and returns structured
    email data with HTML content converted to markdown for AI processing.
    Essential for customer intelligence and interaction history analysis.
    
    Args:
        query (str): Gmail search query (supports Gmail search operators)
        max_results (int): Maximum number of emails to return (default: 10)
        
    Returns:
        List[EmailData]: List of matching emails with markdown content
        
    Example Gmail Query Syntax:
        - "from:customer@example.com" - Emails from specific sender
        - "subject:urgent" - Emails with 'urgent' in subject
        - "has:attachment" - Emails with attachments
        - "newer_than:7d" - Emails from last 7 days
    """
    try:
        results = gmail_service.service.users().messages().list(
            userId='me',
            q=query,
            maxResults=max_results
        ).execute()
        
        messages = results.get('messages', [])
        email_list = []
        
        for message in messages:
            msg_detail = gmail_service.service.users().messages().get(
                userId='me',
                id=message['id'],
                format='full'
            ).execute()
            
            headers = gmail_service._extract_headers(msg_detail['payload']['headers'])
            body_markdown = gmail_service._extract_email_body(msg_detail['payload'])
            
            email_data = EmailData(
                id=message['id'],
                thread_id=msg_detail['threadId'],
                subject=headers.get('Subject', 'No Subject'),
                sender=headers.get('From', 'Unknown'),
                recipient=headers.get('To', 'Unknown'),
                date=headers.get('Date', 'Unknown'),
                body_markdown=body_markdown,
                snippet=msg_detail.get('snippet', ''),
                labels=msg_detail.get('labelIds', [])
            )
            email_list.append(email_data)
        
        return email_list
    
    except Exception as e:
        return []

@mcp_gmail.tool()
async def get_email_thread(thread_id: str) -> EmailThread:
    """
    Get complete email thread with markdown content.
    
    Retrieves an entire email conversation thread with all messages,
    participants, and metadata. Essential for understanding full context
    of customer interactions and conversation history.
    
    Args:
        thread_id (str): Gmail thread ID to retrieve
        
    Returns:
        EmailThread: Complete thread with all messages and metadata
        
    Note:
        - Messages are returned in chronological order
        - HTML content is converted to markdown
        - Includes participant count and message statistics
    """
    try:
        thread = gmail_service.service.users().threads().get(
            userId='me',
            id=thread_id,
            format='full'
        ).execute()
        
        messages = []
        participants = set()
        subject = "No Subject"
        
        for msg in thread['messages']:
            headers = gmail_service._extract_headers(msg['payload']['headers'])
            body_markdown = gmail_service._extract_email_body(msg['payload'])
            
            participants.add(headers.get('From', 'Unknown'))
            participants.add(headers.get('To', 'Unknown'))
            
            if not subject or subject == "No Subject":
                subject = headers.get('Subject', 'No Subject')
            
            email_data = EmailData(
                id=msg['id'],
                thread_id=thread_id,
                subject=headers.get('Subject', 'No Subject'),
                sender=headers.get('From', 'Unknown'),
                recipient=headers.get('To', 'Unknown'),
                date=headers.get('Date', 'Unknown'),
                body_markdown=body_markdown,
                snippet=msg.get('snippet', ''),
                labels=msg.get('labelIds', [])
            )
            messages.append(email_data)
        
        return EmailThread(
            thread_id=thread_id,
            subject=subject,
            messages=messages,
            participant_count=len(participants),
            message_count=len(messages)
        )
    
    except Exception as e:
        return EmailThread(
            thread_id=thread_id,
            subject="Error",
            messages=[],
            participant_count=0,
            message_count=0
        )

@mcp_gmail.tool()
async def mark_email_handled(email_id: str, status: str) -> Dict[str, Any]:
    """Mark email as handled with custom label"""
    try:
        # Add custom label for tracking
        label_name = f"SUPPORT_{status.upper()}"
        
        # Try to create label if it doesn't exist
        try:
            gmail_service.service.users().labels().create(
                userId='me',
                body={
                    'name': label_name,
                    'labelListVisibility': 'labelShow',
                    'messageListVisibility': 'show'
                }
            ).execute()
        except:
            pass  # Label might already exist
        
        # Get label ID
        labels = gmail_service.service.users().labels().list(userId='me').execute()
        label_id = None
        for label in labels['labels']:
            if label['name'] == label_name:
                label_id = label['id']
                break
        
        if label_id:
            gmail_service.service.users().messages().modify(
                userId='me',
                id=email_id,
                body={'addLabelIds': [label_id]}
            ).execute()
        
        return {
            "status": "success",
            "email_id": email_id,
            "marked_as": status,
            "timestamp": datetime.now().isoformat()
        }
    
    except Exception as e:
        return {"status": "error", "message": str(e)}

# MCP Resources
@mcp_gmail.resource("email://recent/{count}")
def get_recent_emails(count: int) -> str:
    """Get recent emails for context (markdown format)"""
    try:
        results = gmail_service.service.users().messages().list(
            userId='me',
            maxResults=min(count, 20)
        ).execute()
        
        messages = results.get('messages', [])
        recent_emails = []
        
        for message in messages[:count]:
            msg_detail = gmail_service.service.users().messages().get(
                userId='me',
                id=message['id'],
                format='full'
            ).execute()
            
            headers = gmail_service._extract_headers(msg_detail['payload']['headers'])
            body_markdown = gmail_service._extract_email_body(msg_detail['payload'])
            
            email_md = f"""## Email: {headers.get('Subject', 'No Subject')}
**From:** {headers.get('From', 'Unknown')}  
**To:** {headers.get('To', 'Unknown')}  
**Date:** {headers.get('Date', 'Unknown')}  

{body_markdown}

---
"""
            recent_emails.append(email_md)
        
        return "\n".join(recent_emails)
    
    except Exception as e:
        return f"Error retrieving recent emails: {str(e)}"

@mcp_gmail.resource("email://thread/{thread_id}")
def get_thread_resource(thread_id: str) -> str:
    """Get email thread as markdown resource"""
    try:
        thread = gmail_service.service.users().threads().get(
            userId='me',
            id=thread_id,
            format='full'
        ).execute()
        
        thread_md = f"# Email Thread: {thread_id}\n\n"
        
        for i, msg in enumerate(thread['messages']):
            headers = gmail_service._extract_headers(msg['payload']['headers'])
            body_markdown = gmail_service._extract_email_body(msg['payload'])
            
            thread_md += f"""## Message {i+1}
**From:** {headers.get('From', 'Unknown')}  
**To:** {headers.get('To', 'Unknown')}  
**Date:** {headers.get('Date', 'Unknown')}  
**Subject:** {headers.get('Subject', 'No Subject')}  

{body_markdown}

---

"""
        
        return thread_md
    
    except Exception as e:
        return f"Error retrieving thread {thread_id}: {str(e)}"

@mcp_gmail.resource("email://templates/responses")
def get_email_templates() -> str:
    """Get email response templates"""
    return """# Email Response Templates

## Professional Response Template
```
Dear [Customer Name],

Thank you for contacting our support team. I understand you're experiencing [issue description].

[Solution/Response]

If you have any further questions or concerns, please don't hesitate to reach out.

Best regards,
[Agent Name]
Customer Support Team
```

## Escalation Template
```
Dear [Customer Name],

Thank you for your patience. Your issue has been escalated to our specialized team for further review.

Ticket ID: [Ticket ID]
Expected Response Time: [Time Frame]

We will keep you updated on the progress.

Best regards,
[Agent Name]
Customer Support Team
```

## Follow-up Template
```
Dear [Customer Name],

I wanted to follow up on your recent support request regarding [issue].

Has the solution we provided resolved your issue? If you're still experiencing problems or have additional questions, please let us know.

Best regards,
[Agent Name]
Customer Support Team
```
"""

# MCP Prompts
@mcp_gmail.prompt(title="Customer Response Template")
def customer_response_template(customer_name: str, issue_description: str, solution: str) -> List[base.Message]:
    """Generate professional customer email response"""
    return [
        base.UserMessage(f"Create a professional email response for customer {customer_name}"),
        base.UserMessage(f"Issue: {issue_description}"),
        base.UserMessage(f"Solution: {solution}"),
        base.AssistantMessage("I'll create a professional, empathetic response that addresses the customer's concern and provides a clear solution.")
    ]

@mcp_gmail.prompt(title="Escalation Email Template")
def escalation_email_template(customer_name: str, ticket_id: str, issue_complexity: str) -> List[base.Message]:
    """Generate escalation notification email"""
    return [
        base.UserMessage(f"Create an escalation email for customer {customer_name}"),
        base.UserMessage(f"Ticket ID: {ticket_id}"),
        base.UserMessage(f"Issue complexity: {issue_complexity}"),
        base.AssistantMessage("I'll create a professional escalation email that sets proper expectations and maintains customer confidence.")
    ]

@mcp_gmail.prompt(title="Follow-up Template")
def follow_up_template(customer_name: str, previous_issue: str, days_since_resolution: int) -> List[base.Message]:
    """Generate follow-up email template"""
    return [
        base.UserMessage(f"Create a follow-up email for customer {customer_name}"),
        base.UserMessage(f"Previous issue: {previous_issue}"),
        base.UserMessage(f"Days since resolution: {days_since_resolution}"),
        base.AssistantMessage("I'll create a thoughtful follow-up email to ensure customer satisfaction and gather feedback.")
    ]

if __name__ == "__main__":
    import uvicorn
    port = int(os.getenv('PORT', 8001))
    app = mcp_gmail.streamable_http_app()
    uvicorn.run(app, host="0.0.0.0", port=port)