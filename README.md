# Resume Parser

A Python script that uses the Google Gemini API to parse resumes and extract structured data from PDF files. This tool can process a single resume or multiple resumes in a batch, and it outputs the extracted information in JSON format.

## Setup

1. **Clone the repository:**
   ```bash
   git clone https://github.com/nitin-io/resume_parser.git
   cd resume_parser
   ```

2. **Install dependencies:**

   This project requires Python 3.13 or higher.

   ```bash
   uv install
   ```

   In case not have uv installed.

   ```bash
   pip install uv
   ```

3. **Set up your environment variables:**

   If using linux or mac, Just run this command.

   ```bash
   export GEMINI_API_KEY=your_api_key
   ```

## Usage

To parse a single resume:

```bash
python parse_resume_gemini.py /path/to/your/resume.pdf
```

To parse multiple resumes:

```bash
python ai_generated.py /path/to/resume1.pdf /path/to/resume2.pdf
```

The script will print the extracted data to the console in JSON format.
