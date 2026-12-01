import os

import csv
from sys import argv, exit

from bs4 import BeautifulSoup

import springer_scraper


class BibEntry(object):
	def __init__(self):
		self.Item_Title = None
		self.Publication_Title = None
		self.Book_Series_Title = None
		self.Journal_Volume = None
		self.Journal_Issue = None
		self.Item_DOI = None
		self.Authors = None
		self.Publication_Year = None
		self.URL = None
		self.Content_Type = None
		self.abstract = None

	def generate_bib(self, header_id: str) -> str:
		"""
		Based on its members, returns
		a string in .bib format entry
		"""

		match self.Content_Type:
			case 'Article':
				bibEntryType = 'article'  # journal article
				journal_book = "journal = {" + self.Publication_Title + "},\n\t"
			case 'Conference paper':
				bibEntryType = 'inproceedings'
				journal_book = "booktitle = {" + self.Publication_Title + "},\n\t"
			case _:
				raise NotImplementedError(f'Unknown content type {self.Content_Type}')

		header = "@" + bibEntryType + "{" + header_id + ",\n\t"
		author = "author = {" + self.Authors + "},\n\t"
		title = "title = {" + self.Item_Title + "},\n\t"

		volume = "volume = {" + str(self.Journal_Volume) + "},\n\t"
		number = "number = {" + str(self.Journal_Issue) + "},\n\t"
		year = "year = {" + str(self.Publication_Year) + "},\n\t"
		url = "url = {" + str(self.URL) + "},\n\t"
		doi = "doi = {" + str(self.Item_DOI) + "},\n}\n\n"
		return header + author + title + journal_book + volume + number + year + url + doi


def _get_bibentries(filepath: str) -> list:
	bibentries = []
	session = springer_scraper.make_session()
	with open(filepath, encoding='utf-8') as f:
		reader = csv.reader(f, delimiter=',')
		next(reader)  # skip the header
		index = 0
		for row in reader:
			index += 1
			print(index)
			bibentry = BibEntry()
			bibentry.Item_Title = row[0]
			bibentry.Publication_Title = row[1]
			bibentry.Book_Series_Title = row[2]
			bibentry.Journal_Volume = row[3]
			bibentry.Journal_Issue = row[4]
			bibentry.Item_DOI = row[5]
			bibentry.Authors = row[6]
			bibentry.Publication_Year = row[7]
			bibentry.URL = row[8]
			bibentry.Content_Type = row[9]
			bibentries.append(bibentry.generate_bib(str(index)))

			html = springer_scraper.downloadPage(session, bibentry.URL, r'B:\puzzle-survey\springer')
			if filterByCss(html, '.app-article-access'):
				print('Paper accessible')
			else:
				print('paper is not accessible')
	return bibentries


def filterByCss(html, cssSelector):
	soup = BeautifulSoup(html, "lxml")
	el = soup.select_one(cssSelector)
	return el


def convert_csv2bib(filepath: str) -> bool:
	"""
	It converts a .csv in SpringerLink format
	to a valid .bib with the same name, just
	changing extension.

	ATTENTION: if a .bib file with the same name aready exists,
	it will be appended!

	:param filepath: a path to a .csv file
	:return: True if .bib file was created, False otherwise.
	"""
	bibentries = _get_bibentries(filepath)
	p = filepath.rfind('.')
	bibfile = filepath[0:p] + ".bib"
	with open(bibfile, 'w', encoding='utf-8') as f:
		for bib in bibentries:
			f.write(bib)


if __name__ == "__main__":
	try:
		filepath = argv[1]
	except:
		print("Usage: python springer_csv2bib <filepath.csv>")
		exit(0)
	convert_csv2bib(filepath=argv[1])
