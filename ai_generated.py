"""
Resume Parser Module
Extracts structured information from resume PDFs using PyMuPDF and Google GenAI.
"""

import pymupdf
from google import genai
import json
import sys
from pathlib import Path
from typing import Dict, Optional, Union
from dataclasses import dataclass, asdict


class ResumeParserError(Exception):
    """Custom exception for resume parsing errors."""
    pass


@dataclass
class ResumeData:
    """Structured resume data."""
    name: str
    email: str
    phone: str
    experience: int
    country_code: Optional[str]

    def to_dict(self) -> Dict:
        """Convert to dictionary."""
        return asdict(self)

    def to_json(self, indent: int = 2) -> str:
        """Convert to JSON string."""
        return json.dumps(asdict(self), indent=indent)


class ResumeParser:
    """
    Parser for extracting structured data from resume PDFs.

    This class provides a complete solution for parsing resumes, including
    PDF text extraction, AI-powered information extraction, and structured output.

    Example:
        >>> parser = ResumeParser()
        >>> result = parser.parse("resume.pdf")
        >>> print(result.name, result.email)
    """

    # Class constants
    MAXIMUM_TEXT_LENGTH = 5000
    DEFAULT_MODEL = "gemini-2.0-flash"

    def __init__(self, api_key: Optional[str] = None, model: str = DEFAULT_MODEL,
                 max_text_length: int = MAXIMUM_TEXT_LENGTH):
        """
        Initialize the resume parser.

        Args:
            api_key: Google GenAI API key (uses environment variable if not provided)
            model: GenAI model name to use for extraction
            max_text_length: Maximum characters to send to AI model
        """
        self.model = model
        self.max_text_length = max_text_length
        self._client = None
        self._api_key = api_key

    @property
    def client(self) -> genai.Client:
        """Lazy-loaded GenAI client."""
        if self._client is None:
            self._client = genai.Client(api_key=self._api_key) if self._api_key else genai.Client()
        return self._client

    def extract_text_from_pdf(self, pdf_path: Union[str, Path]) -> str:
        """
        Extract text content from a PDF file.

        Args:
            pdf_path: Path to the PDF file

        Returns:
            Extracted text content

        Raises:
            ResumeParserError: If PDF cannot be read or is invalid
        """
        try:
            pdf_path = Path(pdf_path)

            # Validate file
            if not pdf_path.exists():
                raise ResumeParserError(f"File not found: {pdf_path}")

            if not pdf_path.suffix.lower() == '.pdf':
                raise ResumeParserError(f"File must be a PDF, got: {pdf_path.suffix}")

            # Extract text
            resume_text = ""
            with pymupdf.open(pdf_path) as doc:
                for page in doc:
                    resume_text += page.get_text()

            # Validate content
            if not resume_text.strip():
                raise ResumeParserError("No text content found in PDF")

            return resume_text

        except pymupdf.FileDataError as e:
            raise ResumeParserError(f"Invalid or corrupted PDF file: {e}")
        except Exception as e:
            if isinstance(e, ResumeParserError):
                raise
            raise ResumeParserError(f"Failed to extract text from PDF: {e}")

    def _truncate_text(self, text: str) -> str:
        """
        Truncate text to maximum length with warning.

        Args:
            text: Input text

        Returns:
            Truncated text
        """
        text_length = len(text)

        if text_length > self.max_text_length:
            print(f"Warning: Resume text ({text_length} chars) exceeds limit "
                  f"({self.max_text_length} chars). Text will be truncated.",
                  file=sys.stderr)
            return text[:self.max_text_length]

        return text

    def _build_extraction_prompt(self, resume_text: str) -> str:
        """
        Build the extraction prompt for GenAI.

        Args:
            resume_text: Resume text content

        Returns:
            Formatted prompt string
        """
        truncated_text = self._truncate_text(resume_text)

        return f"""Extract the following from the given resume text:
- full name (capitalize first letter of first and last name, rest lowercase)
- email
- phone number
- total years of experience (numeric only, if not found set to 0)
- country code (only if present in the phone number, without + prefix, else null)

Return the answer strictly as a JSON object with keys: name, email, phone, experience, country_code.
Do not include any extra text, comments, or code fences in the response. Only output raw JSON.

Resume:
{truncated_text}
"""

    def _clean_response(self, response_text: str) -> str:
        """
        Clean GenAI response text.

        Args:
            response_text: Raw response from GenAI

        Returns:
            Cleaned response text
        """
        cleaned = response_text.strip()

        # Remove common code fence markers
        for marker in ["```json", "```"]:
            cleaned = cleaned.replace(marker, "")

        return cleaned.strip()

    def _parse_and_validate(self, response_text: str) -> Dict:
        """
        Parse and validate GenAI response.

        Args:
            response_text: Raw response from GenAI

        Returns:
            Validated dictionary with resume data

        Raises:
            ResumeParserError: If response is invalid or missing required fields
        """
        try:
            # Clean and parse
            cleaned = self._clean_response(response_text)
            data = json.loads(cleaned)

            # Validate required fields
            required_fields = ["name", "email", "phone", "experience", "country_code"]
            missing = [f for f in required_fields if f not in data]

            if missing:
                raise ResumeParserError(f"Missing required fields in AI response: {', '.join(missing)}")

            # Validate data types
            if not isinstance(data["experience"], (int, float)):
                try:
                    data["experience"] = int(data["experience"])
                except (ValueError, TypeError):
                    data["experience"] = 0

            return data

        except json.JSONDecodeError as e:
            raise ResumeParserError(f"Invalid JSON response from AI: {e}\nResponse: {response_text[:200]}")

    def _extract_with_ai(self, resume_text: str) -> Dict:
        """
        Extract resume data using GenAI.

        Args:
            resume_text: Resume text content

        Returns:
            Dictionary with extracted data

        Raises:
            ResumeParserError: If AI extraction fails
        """
        try:
            prompt = self._build_extraction_prompt(resume_text)

            response = self.client.models.generate_content(
                model=self.model,
                contents=prompt
            )

            return self._parse_and_validate(response.text)

        except Exception as e:
            if isinstance(e, ResumeParserError):
                raise
            raise ResumeParserError(f"AI extraction failed: {e}")

    def parse(self, pdf_path: Union[str, Path], verbose: bool = True) -> ResumeData:
        """
        Parse resume from PDF file.

        This is the main method that orchestrates the entire parsing process.

        Args:
            pdf_path: Path to the resume PDF
            verbose: Print progress messages

        Returns:
            ResumeData object with extracted information

        Raises:
            ResumeParserError: If parsing fails at any stage
        """
        try:
            if verbose:
                print(f"Processing: {pdf_path}")

            # Step 1: Extract text
            resume_text = self.extract_text_from_pdf(pdf_path)

            if verbose:
                print(f"Extracted {len(resume_text)} characters from PDF")

            # Step 2: Extract data with AI
            data = self._extract_with_ai(resume_text)

            # Step 3: Create structured output
            return ResumeData(**data)

        except Exception as e:
            if isinstance(e, ResumeParserError):
                raise
            raise ResumeParserError(f"Parsing failed: {e}")

    def parse_to_dict(self, pdf_path: Union[str, Path], verbose: bool = True) -> Dict:
        """
        Parse resume and return as dictionary.

        Args:
            pdf_path: Path to the resume PDF
            verbose: Print progress messages

        Returns:
            Dictionary with extracted information
        """
        return self.parse(pdf_path, verbose).to_dict()

    def parse_to_json(self, pdf_path: Union[str, Path], indent: int = 2, verbose: bool = True) -> str:
        """
        Parse resume and return as JSON string.

        Args:
            pdf_path: Path to the resume PDF
            indent: JSON indentation level
            verbose: Print progress messages

        Returns:
            JSON string with extracted information
        """
        return self.parse(pdf_path, verbose).to_json(indent=indent)

    def parse_batch(self, pdf_paths: list[Union[str, Path]],
                   continue_on_error: bool = True) -> list[Union[ResumeData, None]]:
        """
        Parse multiple resumes in batch.

        Args:
            pdf_paths: List of paths to resume PDFs
            continue_on_error: Continue processing if a resume fails

        Returns:
            List of ResumeData objects (None for failed resumes if continue_on_error=True)
        """
        results = []

        for i, path in enumerate(pdf_paths, 1):
            try:
                print(f"\nProcessing {i}/{len(pdf_paths)}: {path}")
                result = self.parse(path, verbose=False)
                results.append(result)
                print(f"✓ Success: {result.name}")
            except ResumeParserError as e:
                print(f"✗ Failed: {e}")
                if continue_on_error:
                    results.append(None)
                else:
                    raise

        return results


def main():
    """CLI entry point for resume parser."""
    if len(sys.argv) < 2:
        print("Resume Parser - Extract structured data from resume PDFs")
        print("\nUsage: python resume_parser.py <path_to_resume.pdf> [path2.pdf ...]")
        print("\nError: Missing file path argument")
        sys.exit(1)

    resume_paths = sys.argv[1:]

    try:
        parser = ResumeParser()

        if len(resume_paths) == 1:
            # Single file processing
            result = parser.parse(resume_paths[0])
            print("\n" + "=" * 50)
            print("EXTRACTED RESUME DATA")
            print("=" * 50)
            print(result.to_json())

        else:
            # Batch processing
            results = parser.parse_batch(resume_paths)

            # Summary
            successful = sum(1 for r in results if r is not None)
            print(f"\n{'=' * 50}")
            print(f"Batch Processing Complete: {successful}/{len(results)} successful")
            print("=" * 50)

            # Output all results
            for i, result in enumerate(results, 1):
                if result:
                    print(f"\n--- Resume {i} ---")
                    print(result.to_json())

    except ResumeParserError as e:
        print(f"\nError: {e}", file=sys.stderr)
        sys.exit(1)
    except KeyboardInterrupt:
        print("\n\nOperation cancelled by user")
        sys.exit(130)
    except Exception as e:
        print(f"\nUnexpected error: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
