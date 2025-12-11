import io
from pathlib import Path

import pdfplumber
import pandas as pd
from aidial_client import Dial
from bs4 import BeautifulSoup


class DialFileContentExtractor:

    def __init__(self, endpoint: str, api_key: str):
        # Set Dial client with endpoint as base_url and api_key
        self.client = Dial(
            base_url=endpoint,
            api_key=api_key
        )

    def extract_text(self, file_url: str) -> str:
        # 1. Download with Dial client file by `file_url` (files -> download)
        file_data = self.client.files.download(file_url)

        # 2. Get downloaded file name and content
        # Handle different return types from download method
        content = file_data.get_content()
        filename = file_data.filename
        # 3. Get file extension, use for this `Path(filename).suffix.lower()`
        file_extension = Path(filename).suffix.lower()
        
        # 4. Call `__extract_text` and return its result
        return self.__extract_text(content, file_extension, filename)

    def __extract_text(self, file_content: bytes, file_extension: str, filename: str) -> str:
        """Extract text content based on file type."""
        # Wrap in `try-except` block:
        try:
            #   1. if `file_extension` is '.txt' then return `file_content.decode('utf-8', errors='ignore')`
            if file_extension == '.txt':
                return file_content.decode('utf-8', errors='ignore')
            
            #   2. if `file_extension` is '.pdf' then:
            elif file_extension == '.pdf':
                #       - load it with `io.BytesIO(file_content)`
                pdf_bytes = io.BytesIO(file_content)
                #       - with pdfplumber.open PDF files bites
                #       - iterate through created pages adn create array with extracted page text
                page_texts = []
                with pdfplumber.open(pdf_bytes) as pdf:
                    for page in pdf.pages:
                        page_text = page.extract_text()
                        if page_text:
                            page_texts.append(page_text)
                #       - return it joined with `\n`
                return '\n'.join(page_texts)
            
            #   3. if `file_extension` is '.csv' then:
            elif file_extension == '.csv':
                #       - decode `file_content` with encoding 'utf-8' and errors='ignore'
                decoded_text_content = file_content.decode('utf-8', errors='ignore')
                #       - create csv buffer from `io.StringIO(decoded_text_content)`
                csv_buffer = io.StringIO(decoded_text_content)
                #       - read csv with pandas (pd) as dataframe
                df = pd.read_csv(csv_buffer)
                #       - return dataframe to markdown (index=False)
                return df.to_markdown(index=False)
            
            #   4. if `file_extension` is in ['.html', '.htm'] then:
            elif file_extension in ['.html', '.htm']:
                #       - decode `file_content` with encoding 'utf-8' and errors='ignore'
                decoded_html_content = file_content.decode('utf-8', errors='ignore')
                #       - create BeautifulSoup with decoded html content, features set as 'html.parser' as `soup`
                soup = BeautifulSoup(decoded_html_content, features='html.parser')
                #       - remove script and style elements: iterate through `soup(["script", "style"])` and `decompose` those scripts
                for element in soup(["script", "style"]):
                    element.decompose()
                #       - return `soup.get_text(separator='\n', strip=True)`
                return soup.get_text(separator='\n', strip=True)
            
            #   5. otherwise return it as decoded `file_content` with encoding 'utf-8' and errors='ignore'
            else:
                return file_content.decode('utf-8', errors='ignore')
        except Exception as e:
            # except:
            #   print an error and return empty string
            print(f"Error extracting text from file {filename}: {e}")
            return ""
