import typing

import numpy as np
from plum import dispatch

import trees


def getRecall(tp, ap, zeroDivision=1):
	"""

	:param tp: true positives
	:param ap: actual positives
	:return:
	"""
	return tp / ap if ap > 0 else zeroDivision


def getPrecision(tp, dp, zeroDivision=1):
	"""

	:param tp: true positives
	:param dp: total predicted positives
	:return:
	"""
	return tp / dp if dp > 0 else zeroDivision


def pickAtomsTopRecall(poolSize: int, adm, positiveDocs) -> list:
	"""

	:param poolSize:
	:param adm: the first index is row, the second index is column.
	:param positiveDocs:
	:return:
	"""
	adm = adm[:positiveDocs]
	term_recall = adm.sum(axis=0) / positiveDocs
	top_indices = np.argsort(term_recall, descending=True)[:poolSize]
	return list(top_indices)


def pickAtomsTopPrecision(poolSize: int, adm, positiveDocs):
	tdmPos = adm[:positiveDocs]
	tdmNeg = adm[positiveDocs:]
	pos_hits = tdmPos.sum(axis=0)
	neg_hits = tdmNeg.sum(axis=0)
	total_hits = pos_hits + neg_hits
	precision = np.divide(pos_hits, total_hits, out=np.zeros(len(pos_hits), dtype=float), where=total_hits > 0)
	top_indices = np.argsort(precision, descending=True)[:poolSize]
	return top_indices


class DocumentSearchFormula(trees.QueryTree):
	"""
	A formula can be a complex formula connected by 'AND' or 'OR', or
	a simple atom.
	"""

	def __init__(self, operator, children: list[typing.Self]):
		if operator not in ['AND', 'OR', 'ATOM']:
			raise ValueError('Operator must be AND, OR, ATOM.')
		super().__init__(operator, children)

	@dispatch
	def search(self, corpus: np.ndarray):
		assert self.operator != 'ATOM'
		child_results = [child.search(corpus) for child in self.children]

		if self.operator == 'AND':
			return np.logical_and.reduce(child_results)

		return np.logical_or.reduce(child_results)

	def getRecallPrecision(self, corpus: np.ndarray, positiveDocs):
		if corpus.shape[0] < positiveDocs:
			raise ValueError(f'In the corpus matrix, the first {positiveDocs} rows must be positive documents, but the corpus only has {corpus.shape[0]} rows.')

		# search() returns the column corresponding to this atom across all documents.
		matches = self.search(corpus)
		truePositives = np.sum(matches[:positiveDocs])
		predictedPositives = np.sum(matches)

		return getRecall(truePositives, positiveDocs), getPrecision(truePositives, predictedPositives)

	def toString(self, terms):
		s = (' ' + self.operator + ' ').join([child.toString(terms) for child in self.children])
		if len(self.children) > 1:
			s = '(' + s + ')'
		return s


class DocumentSearchAtom(DocumentSearchFormula):
	def __init__(self, atomIndex: int):
		super().__init__('ATOM', [atomIndex])

	def search(self, corpus: np.ndarray):
		"""

		:param corpus: a document-term matrix returned from CountVectorizer().fit_transform().
						In DocumentSearchTree, corpus should be a document-atom matrix.
						An atom is an indivisible search string (although the string can be long).
		:return: the indexes of corpus
		"""
		assert corpus.dtype == bool
		return corpus[:, self.children[0]]

	def toString(self, atoms):
		return atoms[self.children[0]]
