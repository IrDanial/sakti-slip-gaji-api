# OCR Currency Extraction API

A FastAPI microservice that downloads an image from a provided URL (e.g., a Supabase signed URL), runs OCR using RapidOCR, and extracts the bottom-right currency amount using regex.

## Setup

1. Clone the repository
2. Create a virtual environment: `python -m venv venv`
3. Activate the environment: 
   - Windows: `venv\Scripts\activate`
   - Mac/Linux: `source venv/bin/activate`
4. Install dependencies: `pip install -r requirements.txt`

## Running the API

Start the server using Uvicorn:
\`\`\`bash
uvicorn main:app --reload
\`\`\`

The API will be available at `http://127.0.0.1:8000`. 
Interactive Swagger documentation is available at `http://127.0.0.1:8000/docs`.

## Usage

Send a POST request to `/extract` with a JSON payload containing the image URL:

\`\`\`json
{
  "url": "https://example.com/path/to/receipt.jpg"
}
\`\`\`