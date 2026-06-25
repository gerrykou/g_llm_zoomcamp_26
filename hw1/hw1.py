import marimo

__generated_with = "0.23.10"
app = marimo.App(auto_download=["ipynb"])


@app.cell
def _():
    from gitsource import GithubRepositoryDataReader

    reader = GithubRepositoryDataReader(
        repo_owner="DataTalksClub",
        repo_name="llm-zoomcamp",
        commit_id="8c1834d",
        allowed_extensions={"md"},
        filename_filter=lambda path: "/lessons/" in path,
    )

    files = reader.read()
    return (files,)


@app.cell
def _(files):
    documents = []

    for file in files:
        doc = file.parse()
        documents.append(doc)
    return (documents,)


@app.cell
def _(files):
    len(files)
    return


@app.cell
def _(documents):
    documents[0]
    return


@app.cell
def _(documents):
    from minsearch import Index

    index = Index(
        text_fields=["content"],
        keyword_fields=["filename"]
    )

    index.fit(documents)
    return (index,)


@app.cell
def _(index):
    def search(question, course="llm-zoomcamp"):
        # boost_dict = {"question": 2.0, "section": 0.5}
        # filter_dict = {"course": course}

        return index.search(
            question,
            # boost_dict=boost_dict,
            # filter_dict=filter_dict,
            num_results=5
        )

    return (search,)


@app.cell
def _(search):
    search('How does the agentic loop keep calling the model until it stops?')
    return


@app.cell
def _():
    INSTRUCTIONS = '''
    Your task is to answer questions from the course participants
    based on the provided context.

    Use the context to find relevant information and provide accurate
    answers. If the answer is not found in the context,
    respond with "I don't know."
    '''

    PROMPT_TEMPLATE = '''
    QUESTION: {question}

    CONTEXT:
    {context}
    '''.strip()


    class RAGBase:

        def __init__(
            self,
            index,
            llm_client,
            instructions=INSTRUCTIONS,
            prompt_template=PROMPT_TEMPLATE,
            course='llm-zoomcamp',
            model='gpt-5.4-mini'
        ):
            self.index = index
            self.llm_client = llm_client
            self.instructions = instructions
            self.course = course
            self.prompt_template = prompt_template
            self.model = model

        # def search(self, query, num_results=5):
        #     boost_dict = {'question': 3.0,}
        #     filter_dict = {'filename': self.filename}

        #     return self.index.search(
        #         query,
        #         num_results=num_results,
        #         boost_dict=boost_dict,
        #         filter_dict=filter_dict
        #     )

        def search(self, query, num_results=5):
            boost_dict = {'question': 3.0,}
    
            return self.index.search(
                query,
                num_results=num_results,
                boost_dict=boost_dict,
            )

        # def build_context(self, search_results):
        #     lines = []

        #     for doc in search_results:
        #         lines.append(doc['section'])
        #         lines.append('Q: ' + doc['question'])
        #         lines.append('A: ' + doc['answer'])
        #         lines.append('')

        #     return '\n'.join(lines).strip()

        def build_context(self, search_results):
            lines = []
            for doc in search_results:
                fname = doc["filename"]
                content = doc["content"]
    
                if fname:
                    lines.append(f"Filename: {fname}")
                if content:
                    lines.append(content)
    
                lines.append("")  # separator between docs
    
            return "\n".join(lines).strip()

    
        def build_prompt(self, query, search_results):
            context = self.build_context(search_results)
            return self.prompt_template.format(
                question=query, context=context
            )

        def llm(self, prompt):
            input_messages = [
                {'role': 'developer', 'content': self.instructions},
                {'role': 'user', 'content': prompt}
            ]

            response = self.llm_client.responses.create(
                model=self.model,
                input=input_messages
            )

            return response

        def rag(self, query):
            search_results = self.search(query)
            prompt = self.build_prompt(query, search_results)
            answer = self.llm(prompt)
            return answer

    return (RAGBase,)


@app.cell
def _():
    import os
    from dotenv import load_dotenv, find_dotenv

    from openai import OpenAI

    load_dotenv(find_dotenv())

    api_key = os.getenv("HF_TOKEN")


    aiclient = OpenAI(
        base_url="https://router.huggingface.co/v1",
        api_key=api_key
    )
    return (aiclient,)


@app.cell
def _(RAGBase, aiclient, index):
    myrag = RAGBase(index=index, llm_client=aiclient, model="openai/gpt-oss-120b")
    return (myrag,)


@app.cell
def _():
    # def llm(prompt, aiclient):
    #     response = aiclient.responses.create(
    #         model="openai/gpt-oss-120b", #openai/gpt-oss-120b
    #         input=prompt
    #     )
    #     return response
    return


@app.cell
def _(myrag):
    q= "How does the agentic loop keep calling the model until it stops?"
    myres = myrag.rag(query=q)
    return myres, q


@app.cell
def _(myres):
    myres
    return


@app.cell
def _(myrag, q):
    myrag.rag(query=q)
    return


@app.cell
def _(myres):
    myres.output_text
    return


@app.cell
def _(myres):
    myres.usage.output_tokens
    return


@app.cell
def _(myrag, q):
    myrag.search(query = q)
    return


@app.cell
def _():
    return


@app.cell
def _():
    return


@app.cell
def _():
    return


@app.cell
def _():
    return


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
