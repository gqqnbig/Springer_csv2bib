import itertools
import pathlib
import re
import sys

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer

import ngram
import trees


def getPossibleTerms(documents):
	# forbiddenAnywhere = ['large', 'language', 'model', 'llm', 'llms',
	# 					 'that']
	forbiddenStartEnd = [r'\w{1,2}',  # stop words
						 'and', 'the', 'for']

	# exp1 = r'\b(' + ('|'.join(p for p in forbiddenAnywhere)) + r')\b'
	exp2 = '|'.join(t for p in forbiddenStartEnd for t in ['^' + p + r'\b', r'\b' + p + '$'])

	ngrams = list()
	for n in range(1, 3):  # ngram up to 3, eg. Game of 24.
		for g in ngram.generateNGrams(documents, n):
			t = ' '.join(g)
			if re.search(exp2, t):
				continue

			ngrams.append(t)
	return ngrams


def loadCorpus(folder):
	"""

	:param folder:
	:return: list of terms, and a document-term matrix. A term is an unigram up to 3-gram.
	"""
	corpus = ngram.loadDocuments(pathlib.Path(folder))

	terms = getPossibleTerms(list(corpus.values()))
	print(f'Total terms: {len(terms)}')

	# Build term-document matrix with CountVectorizer
	allDocs = [' '.join(v) for k, v in corpus.items()]

	vocab = {term: idx for idx, term in enumerate(terms)}
	vectorizer = CountVectorizer(vocabulary=vocab,  # ngram_range=(1, 3),
								 binary=True,  # token_pattern=r'\w+'
								 )
	tdm = vectorizer.fit_transform(allDocs).toarray().astype(bool)

	names = vectorizer.get_feature_names_out()
	assert any(' ' in n for n in names)
	return terms, tdm


if __name__ == '__main__':
	terms, tdm = loadCorpus(r'D:\systematic-mapping\corpora\seed')
	print(f'Term-document matrix: {tdm.shape}')
	nDocs = tdm.shape[0]

	# Top-K terms for AND candidates (by number of docs hit)
	try:
		p = sys.argv.index('--pool-size')
		poolSize = sys.argv[p + 1]
	except:
		poolSize = 200
	doc_hits = tdm.sum(axis=0)
	top_indices = np.argsort(doc_hits)[-poolSize:]
	topTerms = [terms[i] for i in top_indices]
	print(f'Top {poolSize} terms selected for AND candidates')

	# AND pair hit vectors
	and_pairs = list(itertools.combinations(range(poolSize), 2))
	and_hits = np.zeros((nDocs, len(and_pairs)), dtype=bool)
	for idx, (a, b) in enumerate(and_pairs):
		and_hits[:, idx] = tdm[:, top_indices[a]] & tdm[:, top_indices[b]]
	print(f'AND candidates: {len(and_pairs)}')

	# All candidate hit vectors: single terms + AND pairs
	all_hits = np.hstack([tdm, and_hits])
	clause_info = [(t,) for t in terms] + [(topTerms[a], topTerms[b]) for a, b in and_pairs]
	print(f'Total candidates: {all_hits.shape[1]}')

	# Greedy DNF search: maximize recall (up to 7 OR clauses)
	y_pred = np.zeros(nDocs, dtype=bool)
	selectedClauses = []
	for i in range(7):
		new_preds = y_pred[:, None] | all_hits
		recall = new_preds.sum(axis=0) / nDocs

		best_idx = int(np.argmax(recall))
		bestRecall = recall[best_idx]

		y_pred = y_pred | all_hits[:, best_idx]
		selectedClauses.append(clause_info[best_idx])

		label = ' AND '.join(clause_info[best_idx])
		print(f'  Pick {i + 1}: {label!r} (recall={bestRecall:.3f})')
		if bestRecall >= 1.0:
			break

	# Build final QueryTree for display
	orChildren = []
	for clause in selectedClauses:
		if len(clause) == 1:
			orChildren.append(clause[0])
		else:
			orChildren.append(trees.QueryTree('AND', list(clause)))
	query = trees.QueryTree('OR', orChildren)
	print(f'\nFinal query ({len(selectedClauses)} clauses):')
	print(f'  {query}')
	print(f'  Recall: {y_pred.sum()}/{nDocs} ({y_pred.sum() / nDocs:.3f})')
