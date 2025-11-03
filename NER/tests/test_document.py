'''
Unittests for document.py
'''
import unittest

from NER.document import write_document, read_document


class TestDocumentIO(unittest.TestCase):
    '''
    Tests the reading and writing of documents.
    '''

    def test(self):
        test_string = "\
important	|O\n\
in	|O\n\
the	|O\n\
pathogenesis	|O\n\
of	|O\n\
von	|B-DISEASE\n\
Hippel-Lindau	|I-DISEASE\n\
disease	|I-DISEASE\n\
and	|O\n\
RCC	|B-DISEASE\n\
.	|O\n\
.	|O\n\
\n\
\n\
Adult	|B-DISEASE\n\
onset	|I-DISEASE\n\
globoid	|I-DISEASE\n\
cell	|I-DISEASE\n\
leukodystrophy	|I-DISEASE\n\
(	|O\n\
Krabbe	|B-DISEASE\n"
        test_lines = test_string.splitlines()

        # Check if read and rewriting is an idempotent operation
        self.assertEqual(write_document(read_document(test_lines)), test_string)


class TestDocumentSplit(unittest.TestCase):
    '''
    Tests the reading and writing of documents.
    '''

    def test(self):
        test_string = "\
\n\
important	|O\n\
in	|O\n\
the	|O\n\
pathogenesis	|O\n\
of	|O\n\
von	|B-DISEASE\n\
Hippel-Lindau	|I-DISEASE\n\
disease	|I-DISEASE\n\
and	|O\n\
RCC	|B-DISEASE\n\
.	|O\n\
Adult	|B-DISEASE\n\
onset	|I-DISEASE\n\
globoid	|I-DISEASE\n\
.	|O\n\
.	|O\n\
\n\
\n\
\n\
Adult	|B-DISEASE\n\
\n\
Adult	|B-DISEASE\n\
onset	|I-DISEASE\n\
globoid	|I-DISEASE\n\
cell	|I-DISEASE\n\
leukodystrophy	|I-DISEASE\n\
(	|O\n\
Krabbe	|B-DISEASE\n\
\n"
        test_lines = test_string.splitlines()
        document = read_document(test_lines)
        document_batch = list(document.split(["."]))
        self.assertEqual([len(d.tokens)
                         for d in document_batch], [11, 4, 1, 1, 7])


if __name__ == '__main__':
    unittest.main()
