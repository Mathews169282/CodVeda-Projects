import nbformat as nbf, sys
def build(path, cells):
    nb = nbf.v4.new_notebook()
    nb.cells = [nbf.v4.new_markdown_cell(s.strip()) if t=='md' else nbf.v4.new_code_cell(s.strip()) for t,s in cells]
    nb.metadata['kernelspec']={'name':'python3','display_name':'Python 3','language':'python'}
    nbf.write(nb, path)
