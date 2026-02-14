import PyPDF2

pdf_path = "CAP6617 Project Proposal.pdf"
output_path = "proposal_text.txt"

try:
    with open(pdf_path, 'rb') as pdf_file:
        pdf_reader = PyPDF2.PdfReader(pdf_file)
        text = ""
        for page in pdf_reader.pages:
            text += page.extract_text() + "\n"
    
    with open(output_path, 'w', encoding='utf-8') as text_file:
        text_file.write(text)
    print("Successfully extracted text to", output_path)
except Exception as e:
    print(f"Error extracting text: {e}")
