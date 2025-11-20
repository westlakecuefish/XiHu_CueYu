import os
import networkx as nx
from PyPDF2 import PdfReader

class GraphRAG:
    def __init__(self, pdf_files, mode="page", chunk_size=1000):
        self.pdf_files = pdf_files
        self.mode = mode  # 'page' or 'chunk'
        self.chunk_size = chunk_size
        self.graph = nx.DiGraph()
        if mode == "page":
            self._build_graph_by_page()
        elif mode == "chunk":
            self._build_graph_by_chunks()
        else:
            raise ValueError(f"Unsupported mode: {mode}")

    def _build_graph_by_page(self):
        for pdf_path in self.pdf_files:
            reader = PdfReader(pdf_path)
            basename = os.path.basename(pdf_path)
            for i, page in enumerate(reader.pages):
                text = page.extract_text() or ""
                node_id = f"{basename}_page{i+1}"
                self.graph.add_node(node_id, type="page", text=text, pdf=basename, page=i+1)
                if i > 0:
                    prev_id = f"{basename}_page{i}"
                    self.graph.add_edge(prev_id, node_id, relation="next_page")

    def _build_graph_by_chunks(self):
        import itertools
        for pdf_path in self.pdf_files:
            reader = PdfReader(pdf_path)
            basename = os.path.basename(pdf_path)
            # Merge all page texts
            full_text = "".join([page.extract_text() or "" for page in reader.pages])
            # Split by chunk
            chunks = [full_text[i:i+self.chunk_size] for i in range(0, len(full_text), self.chunk_size)]
            for i, chunk in enumerate(chunks):
                node_id = f"{basename}_chunk{i+1}"
                self.graph.add_node(node_id, type="chunk", text=chunk, pdf=basename, chunk=i+1)
                if i > 0:
                    prev_id = f"{basename}_chunk{i}"
                    self.graph.add_edge(prev_id, node_id, relation="next_chunk")

    def most_relevant_node(self, query, retriever_fn):
        node_texts = [self.graph.nodes[n]["text"] for n in self.graph.nodes]
        idx = retriever_fn(query, node_texts)
        return list(self.graph.nodes)[idx]

    def get_context(self, node_id, window=1):
        node = self.graph.nodes[node_id]
        context = node["text"]
        # Branch by page and by chunk
        if self.mode == "page":
            idx = node["page"] - 1
            basename = node["pdf"]
            for i in range(1, window+1):
                prev_idx = max(idx+1-i,1)
                prev_id = f"{basename}_page{prev_idx}"
                if prev_id in self.graph.nodes and prev_id != node_id:
                    context = self.graph.nodes[prev_id]['text'] + "\n" + context
            n_page = sum(1 for n in self.graph.nodes if self.graph.nodes[n]["pdf"]==basename)
            for i in range(1, window+1):
                next_idx = min(idx+1+i,n_page)
                next_id = f"{basename}_page{next_idx}"
                if next_id in self.graph.nodes and next_id != node_id:
                    context = context + "\n" + self.graph.nodes[next_id]['text']
            return context
        elif self.mode == "chunk":
            idx = node["chunk"] - 1
            basename = node["pdf"]
            # Previous window chunks
            for i in range(1, window+1):
                prev_idx = max(idx+1-i,1)
                prev_id = f"{basename}_chunk{prev_idx}"
                if prev_id in self.graph.nodes and prev_id != node_id:
                    context = self.graph.nodes[prev_id]['text'] + "\n" + context
            n_chunk = sum(1 for n in self.graph.nodes if self.graph.nodes[n]["pdf"]==basename)
            for i in range(1, window+1):
                next_idx = min(idx+1+i,n_chunk)
                next_id = f"{basename}_chunk{next_idx}"
                if next_id in self.graph.nodes and next_id != node_id:
                    context = context + "\n" + self.graph.nodes[next_id]['text']
            return context
        else:
            return context