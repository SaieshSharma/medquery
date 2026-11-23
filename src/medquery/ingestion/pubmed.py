import re
import time
import xml.etree.ElementTree as ET
from urllib.parse import urlencode
from urllib.request import urlopen

from medquery.schemas.document import Document

EUTILS_BASE_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
TOOL_NAME = "medquery"
FETCH_BATCH_SIZE = 100


def _request_xml(endpoint: str, params: dict[str, str]) -> ET.Element:
    url = f"{EUTILS_BASE_URL}/{endpoint}?{urlencode(params)}"
    with urlopen(url, timeout=30) as response:
        root = ET.fromstring(response.read())
    error = root.findtext("ERROR")
    if error:
        raise ValueError(f"NCBI E-utilities returned an error: {error}")
    return root


def _clean_text(element: ET.Element | None) -> str:
    if element is None:
        return ""
    return re.sub(r"\s+", " ", " ".join(element.itertext())).strip()


def _make_document(article: ET.Element) -> Document | None:
    citation = article.find("MedlineCitation")
    article_data = citation.find("Article") if citation is not None else None
    if citation is None or article_data is None:
        return None

    pmid = (citation.findtext("PMID") or "").strip()
    title = _clean_text(article_data.find("ArticleTitle"))
    abstract_element = article_data.find("Abstract")
    if not pmid or not title or abstract_element is None:
        return None

    abstract_parts = []
    for abstract_section in abstract_element.findall("AbstractText"):
        section_text = _clean_text(abstract_section)
        if not section_text:
            continue
        label = abstract_section.get("Label")
        abstract_parts.append(
            f"{label}: {section_text}" if label else section_text
        )

    if not abstract_parts:
        return None

    journal = _clean_text(article_data.find("Journal/Title"))
    publication_date = _clean_text(
        article_data.find("Journal/JournalIssue/PubDate")
    )
    doi = None
    article_ids = article.find("PubmedData/ArticleIdList")
    if article_ids is not None:
        for article_id in article_ids.findall("ArticleId"):
            if article_id.get("IdType") == "doi":
                doi = _clean_text(article_id)
                break

    mesh_headings = []
    mesh_list = citation.find("MeshHeadingList")
    if mesh_list is not None:
        mesh_headings = [
            _clean_text(heading.find("DescriptorName"))
            for heading in mesh_list.findall("MeshHeading")
            if _clean_text(heading.find("DescriptorName"))
        ]

    text = f"Title: {title}\nAbstract: {' '.join(abstract_parts)}"
    return Document(
        text=text,
        source="pubmed",
        document_id=pmid,
        metadata={
            "source_name": "PubMed",
            "url": f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
            "focus": "; ".join(mesh_headings),
            "journal": journal,
            "publication_date": publication_date,
            "doi": doi,
        },
    )


def fetch_pubmed_documents(
    query: str,
    max_results: int,
    email: str,
    api_key: str | None = None,
) -> list[Document]:
    if not query.strip():
        raise ValueError("PubMed query cannot be empty.")
    if not 1 <= max_results <= 10_000:
        raise ValueError("max_results must be between 1 and 10000.")
    if not email.strip():
        raise ValueError("An NCBI contact email is required.")

    params = {
        "db": "pubmed",
        "term": query,
        "retmax": str(max_results),
        "retmode": "xml",
        "sort": "relevance",
        "tool": TOOL_NAME,
        "email": email,
    }
    if api_key:
        params["api_key"] = api_key

    search_response = _request_xml("esearch.fcgi", params)
    ids = [
        element.text
        for element in search_response.findall(".//Id")
        if element.text
    ]
    documents: list[Document] = []

    for start in range(0, len(ids), FETCH_BATCH_SIZE):
        if start:
            time.sleep(0.34)

        batch_params = {
            "db": "pubmed",
            "id": ",".join(ids[start : start + FETCH_BATCH_SIZE]),
            "retmode": "xml",
            "rettype": "abstract",
            "tool": TOOL_NAME,
            "email": email,
        }
        if api_key:
            batch_params["api_key"] = api_key

        fetch_response = _request_xml("efetch.fcgi", batch_params)
        for article in fetch_response.findall("PubmedArticle"):
            document = _make_document(article)
            if document is not None:
                documents.append(document)

    return documents
