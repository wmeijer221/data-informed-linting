import csv
import os
import sys
import random
import regex as re

from collections.abc import Sequence, Generator
from pathlib import Path
from typing import Any, Tuple


_DEFAULT_ESTIMATION_SAMPLE = 10
_DEFAULT_WITH_HEADER = False
_DEFAULT_ENCODING = "utf-8"
_DEFAULT_ADJUSTED_SAMPLE_MULTIPLIER = 2
_DEFAULT_SAMPLE_RETRY_MAXIMUM = 50


class RapidCsvSampler:
    """
    A class for sampling and parsing CSV data efficiently.

    The `RapidCsvSampler` class provides methods to sample rows from a CSV dataset,
    estimate the number of rows and row sizes, and parse the header, without having
    to read the entire dataset. The sampling can be based on a specific sample size
    or a sample fraction, and the class supports generating sampled indices for
    efficient access to CSV rows.
    """

    def __init__(
        self,
        csv_path: Path,
        with_header: bool = _DEFAULT_WITH_HEADER,
        estimation_sample: int = _DEFAULT_ESTIMATION_SAMPLE,
        encoding: str = _DEFAULT_ENCODING,
        adjusted_sample_multiplier: "float | int" = _DEFAULT_ADJUSTED_SAMPLE_MULTIPLIER,
        sample_retry_maximum: int = _DEFAULT_SAMPLE_RETRY_MAXIMUM,
        **csv_reader_kwargs,
    ):
        """
        This constructor sets up the initial configuration for sampling CSV data,
        including the file path, header handling, sampling estimation, encoding,
        and other optional parameters for the CSV reader.

        Args:
            csv_path (Path): The file path of the CSV file to sample from. This
            is a required argument.
            with_header (bool, optional): Whether the CSV file contains a header
            row. Defaults to `_DEFAULT_WITH_HEADER`.
            estimation_sample (int, optional): The number of rows to use for
            estimation the dataset's row count. Defaults to `_DEFAULT_ESTIMATION_SAMPLE`.
            encoding (str, optional): The character encoding to use when reading
            the CSV file. Defaults to `_DEFAULT_ENCODING`.
            adjusted_sample_multiplier (float | int, optional): A multiplier for
            adjusting the bytes read when constructing the sample. Lower values
            negatively affect whether an entry can be successfully read. Defaults
            to `_DEFAULT_ADJUSTED_SAMPLE_MULTIPLIER`.
            **csv_reader_kwargs (optional): Additional keyword arguments to pass
            to the CSV reader, allowing customization of how the file is read (e.g.,
            delimiter, quote character, etc.).

        Raises:
            ValueError: If the specified CSV file at `csv_path` is not a CSV file,
            or the adjusted sample multiplier is smaller than 0.
            FileNotFoundError: If the specified CSV file at `csv_path` cannot be
            found or opened.
            IOError: If there is an issue reading the file (e.g., permission errors,
            corrupted file).

        Example:
            >>> csv_path = Path("./data.csv").absolute()
            >>> sampler = RapidCsvSampler(csv_path)
            >>> sampler_with_header = RapidCsvSampler(csv_path, with_header=True)
            >>> sampler_with_encoding = RapidCsvSampler(csv_path, encoding="utf-8")
        """

        if csv_path.suffix != ".csv":
            raise ValueError(f"Invalid file name '{csv_path}'. It should be an existing .csv file.")
        if not csv_path.exists():
            raise FileNotFoundError(csv_path)
        if adjusted_sample_multiplier <= 0:
            raise ValueError(
                f"Adjusted sample multiplier '{adjusted_sample_multiplier}' should be greater than zero, {csv_path=}."
            )

        self.__path: Path = csv_path
        self.__with_header: bool = with_header
        self.__estimation_sample: int = estimation_sample
        self.__encoding: str = encoding
        self.__adjusted_sample_multiplier: "float | int" = adjusted_sample_multiplier
        self.__csv_reader_kwargs = csv_reader_kwargs
        self.__sample_retry_maximum = sample_retry_maximum

        self.__header: "Sequence[Any] | None" = None
        self.__rows: "int | None" = None
        self.__row_size: "int | None" = None

    def sample_csv(
        self,
        sample_size: int = 0,
        sample_fraction: float = 0,
        sample_less_if_necessary: bool = False,
        parse_to_csv: bool = True,
    ) -> Generator[Sequence[Any]]:
        """
        Samples rows from a CSV dataset based on a given sample size or fraction.

        This method generates a sequence of sampled rows from a CSV file or dataset.
        The sampling can either be done using a specific number of rows (`sample_size`)
        or a fraction of the dataset (`sample_fraction`).

        Args:
            sample_size (int, optional): The number of rows to sample. Defaults to 0.
            sample_fraction (float, optional): The fraction of the dataset to sample.
            Defaults to 0.

        Yields:
            Generator[Sequence[Any]]: A generator that yields sampled rows from the
            CSV dataset.

        Raises:
            ValueError: If both `sample_size` and `sample_fraction` are set, if they
            are both zero, or if `sample_fraction` is greater than 1.
            IOError: If there is an issue with reading the CSV file or dataset.

        Example:
            >>> csv_path = Path('./data.csv').absolute()
            >>> sampler = RapidCsvSampler(csv_path)
            >>> for row in sampler.sample_csv(sample_size=10):
            >>>     print(row)
        """

        if (
            sample_size <= 0
            and (sample_fraction <= 0 or sample_fraction > 1)
            or (sample_size > 0 and sample_fraction > 0)
        ):
            raise ValueError(
                f"Specified sample size/fraction is incorrect: {sample_size=}, {sample_fraction=}, {self.__path=}."
            )

        if self.__with_header and self.__header is None:
            self.read_header()
            if parse_to_csv:
                yield self.__header
            else:
                # TODO: This hardcodes ',' as a delimiter. That shouldn't be the case.
                yield ",".join(self.__header)

        if self.__rows is None:
            self.estimate_rows_and_rowsize()

        if sample_size <= 0:
            sample_size = sample_fraction * self.__rows

        if sample_less_if_necessary:
            sample_size = min(self.__rows, sample_size)

        if sample_size >= self.__rows:
            raise ValueError(
                f"Specified sample size is greater than estimated row count {sample_size=}, {self.__rows=}, {self.__path=}."
            )

        sample_indices = self.__generate_sample_indices(sample_size)
        sample = self.__sample(sample_indices)
        if parse_to_csv:
            parsed_sample = self.__parse_sample(sample)
            yield from parsed_sample
        else:
            yield from sample

    def estimate_rows_and_rowsize(self) -> Tuple[int, int]:
        """
        Estimates the number of rows and the size of each row in a CSV dataset.

        This method provides an estimate of how many rows are in the CSV dataset
        and the average size of the rows, which can be useful for memory allocation
        or performance considerations.

        Returns:
            Tuple[int, int]: A tuple where the first value is the estimated number
            of rows, and the second is the estimated size of each row in bytes.

        Example:
            >>> csv_path = Path('./data.csv').absolute()
            >>> sampler = RapidCsvSampler(csv_path)
            >>> num_rows, row_size = sampler.estimate_rows_and_rowsize()
            >>> print(f"Estimated rows: {num_rows}, Row size: {row_size} bytes")
        """

        # TODO: This method starts to fail when the number of columns/rows is small.
        with open(self.__path, "r", encoding=self.__encoding) as csv_file:
            if self.__with_header:
                _ = next(csv_file)
            tot_row_size = 0
            counted_rows = 0
            for _ in range(self.__estimation_sample):
                try:
                    row = next(csv_file)
                except StopIteration:
                    # If the requested sample is greater than the number of actual rows,
                    # the used iterator with run out of entries.
                    break
                counted_rows += 1
                row_size = sys.getsizeof(row)
                tot_row_size += row_size
        estimated_row_size = tot_row_size // counted_rows
        file_size = os.path.getsize(self.__path)
        estimated_rows = file_size // estimated_row_size
        self.__row_size = estimated_row_size
        self.__rows = estimated_rows
        return self.__rows, self.__row_size

    def read_header(self) -> Sequence[Any]:
        """
        Reads the header row of a CSV dataset.

        This method extracts and returns the header row of the CSV dataset, which typically
        contains column names or other metadata.

        Returns:
            Sequence[Any]: A sequence representing the header row of the CSV dataset.

        Example:
            >>> csv_path = Path('./data.csv').absolute()
            >>> sampler = RapidCsvSampler(csv_path, with_header=True)
            >>> header = sampler.read_header()
            >>> print(header)
        """

        with open(self.__path, "r", encoding=self.__encoding) as csv_file:
            csv_reader = csv.reader(csv_file, **self.__csv_reader_kwargs)
            header = next(csv_reader)
            if self.__with_header:
                self.__header = header
        return header

    def __generate_sample_indices(self, sample_size: int) -> Generator[int]:
        result = []
        max_byte = os.path.getsize(self.__path)
        expected_sample_size = 0
        while len(result) < sample_size and (expected_sample_size - len(result)) < self.__sample_retry_maximum:
            expected_sample_size += 1
            start_byte = random.randint(0, max_byte)

            # Check if the new number is at least `min_distance` apart from all others
            if all(abs(start_byte - existing) >= self.__row_size for existing in result):
                result.append(start_byte)
                yield start_byte

    def __sample(self, sample: Sequence[int]) -> Generator[Sequence[str]]:
        row_regex = re.compile(r"(?:\r?\n)(.*?)(?:\r?\n)")
        with open(self.__path, "rb") as csv_file:
            for start_byte in sample:
                # Reads more than necessary to ensure there's a row in the read data.
                adjusted_start_byte = max(0, start_byte - self.__row_size)
                adjusted_length = int(self.__row_size * self.__adjusted_sample_multiplier)

                # Reads random bytes
                csv_file.seek(adjusted_start_byte, 0)
                csv_row = csv_file.read(adjusted_length)
                csv_row = csv_row.decode(encoding=self.__encoding)

                # Identifies row inside read bytes
                # and yields them if there is any
                my_row = row_regex.findall(csv_row)
                if len(my_row) == 0:
                    continue
                # We can always take the first, as the read byte string
                # is too short for a second to be present.
                my_row = my_row[0]
                yield my_row

    def __parse_sample(self, sample: Sequence[str]) -> Generator[Sequence[Any]]:
        csv_reader = csv.reader(sample, **self.__csv_reader_kwargs)
        yield from csv_reader
