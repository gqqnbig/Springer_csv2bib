import json
import os

import csv
import sys
from sys import argv, exit

# from bs4 import BeautifulSoup

# import springer_scraper
import unicodedata


def _mapContentType(contentType):
	match contentType:
		case 'Article':
			return 'article-journal'
		case 'Conference paper':
			return 'paper-conference'
		case _:
			raise NotImplementedError(f'Unknown content type {contentType}')


def clean(value: str):
	value = value.replace('\u2013', '-')
	value = value.replace('\u2018', "'")
	value = value.replace('\u2019', "'")
	value = value.replace('\u201c', '"')
	value = value.replace('\u201d', '"')
	value = value.replace('&#xa0;', ' ')

	# Unicode, for example, has two presentations of a letter e with a hat.
	# The first presentation is a characther that directly shows a letter e with a hat.
	# The second presentation is to use two characters. The first character is a letter e, and the second is a letter hat.
	# The display engine compose the two letters so that they render as a single letter e with a hat.
	#
	# The 'D' option changes letters in the first presentation to the second presentation, so that the second modifier letter can be removed.
	value2 = ''.join(c for c in unicodedata.normalize('NFKD', value)
					 if unicodedata.category(c) != 'Mn')
	return value2


def _get_bibentries(filepath: str) -> list:
	bibEntries = []
	# if not '--clean-up' in sys.argv:
	#     clean = lambda x: x

	# session = springer_scraper.make_session()
	with open(filepath, encoding='utf-8') as f:
		reader = csv.reader(f, delimiter=',')
		next(reader)  # skip the header
		index = 0
		for row in reader:
			index += 1
			print(index)
			bibentry = dict()
			bibentry['id'] = index
			bibentry['title'] = clean(row[0])
			bibentry['container-title'] = clean(row[1])
			assert row[2] == ''
			bibentry['volume'] = row[3]
			bibentry['issue'] = row[4]
			bibentry['DOI'] = row[5]
			bibentry['author'] = [{'literal': clean(row[6])}]
			bibentry["issued"] = {"date-parts": [[row[7]]]}
			bibentry['URL'] = row[8]
			bibentry['type'] = _mapContentType(row[9])

			bibEntries.append(bibentry)
		# bibEntries.append(bibentry.generate_bib(str(index)))
		#
		# html = springer_scraper.downloadPage(session, bibentry.URL, r'B:\puzzle-survey\springer')
		# if filterByCss(html, '.app-article-access'):
		#     print('Paper accessible')
		# else:
		#     print('paper is not accessible')
	return bibEntries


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

	try:
		import jsonschema

		schema = json.load(open("csl-data.json", encoding="utf-8"))

		jsonschema.validate(bibentries, schema)
	except ImportError:
		pass

		p = filepath.rfind('.')

		bibfile = filepath[0:p] + ".json"
		with open(bibfile, 'w', encoding='utf-8') as f:
			json.dump(bibentries, f, indent='\t')


if __name__ == "__main__":
	try:
		filepath = argv[1]
	except:
		print("Usage: python springer_csv2bib <filepath.csv>")
		exit(0)
	convert_csv2bib(filepath=argv[1])
