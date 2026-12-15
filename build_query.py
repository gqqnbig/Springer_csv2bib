import itertools
import pathlib
import re
import sys

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer

import ngram
import trees


def filterTerms(terms):
	# forbiddenAnywhere = ['large', 'language', 'model', 'llm', 'llms',
	# 					 'that']
	forbiddenStartEnd = [r'\w{1,2}',  # stop words
						 'and', 'the', 'for']

	# exp1 = r'\b(' + ('|'.join(p for p in forbiddenAnywhere)) + r')\b'
	exp2 = '|'.join(t for p in forbiddenStartEnd for t in ['^' + p + r'\b', r'\b' + p + '$'])

	filtered = []
	for t in terms:
		# if re.search(exp1, t):
		# 	continue
		if re.search(exp2, t):
			continue
		filtered.append(t)
	return filtered


def loadCorpus(folder):
	"""
	:param folder:
	:return: list of terms, and a document-term matrix. A term is an unigram up to 3-gram.
	"""
	corpus = ngram.loadDocuments(pathlib.Path(folder))
	allDocs = [' '.join(v) for k, v in corpus.items()]

	# possible term: Game of 24
	vectorizer = CountVectorizer(ngram_range=(1, 3), binary=True, token_pattern=r'\w+')
	tdm = vectorizer.fit_transform(allDocs)
	allTerms = vectorizer.get_feature_names_out().tolist()
	# print(f'Raw terms from vectorizer: {len(allTerms)}')

	# Filter unwanted terms, then rebuild matrix with clean vocabulary
	terms = filterTerms(allTerms)
	# print(f'Terms after filtering: {len(terms)}')

	keepIndices = [allTerms.index(t) for t in terms]
	tdm = tdm[:, keepIndices].toarray().astype(bool)

	return terms, tdm


def pickTermsTopRecall(poolSize: int, tdm, ):
	nDocs = tdm.shape[0]
	term_recall = tdm.sum(axis=0) / nDocs
	top_indices = np.argsort(term_recall)[-poolSize:]
	return top_indices


if __name__ == '__main__':
	terms, tdm = loadCorpus(r'D:\systematic-mapping\corpora\seed')
	print(f'Term-document matrix: {tdm.shape}')

	try:
		p = sys.argv.index('--pool-size')
		poolSize = int(sys.argv[p + 1])
	except:
		poolSize = 200
	top_indices = pickTermsTopRecall(poolSize, tdm)
	topTerms = [terms[i] for i in top_indices]
	print(f'Top {poolSize} terms selected for AND candidates')

	nDocs = tdm.shape[0]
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

	# Greedy DNF search: maximize recall
	y_pred = np.zeros(nDocs, dtype=bool)
	selectedClauses = []
	for i in range(6):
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
