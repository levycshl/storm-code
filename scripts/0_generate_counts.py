#!/usr/bin/env python3
"""Convert raw sequencing reads into model input tables."""

from __future__ import annotations

import argparse
import gzip
import operator
import random
import subprocess
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from itertools import groupby
from pathlib import Path

import numpy as np
import pandas as pd
import pysam

from storm.io import PANEL_FILE, count_files

# ==============================================================================
# Constants
# ==============================================================================

PANEL_PATH = Path(__file__).resolve().parents[1] / "data" / PANEL_FILE
GROUPS = ("blood", "tumor")
REQUIRED_COLUMNS = ("sample_id", "patient_id", "group", "flowcell_id", "fastq1", "fastq2")

LIBRARY_STEPS = ("parse_tags", "convert_reads", "align", "merge_alignments", "locus_read_info",
                 "template_info", "count_lengths", "length_loss_factors")
COHORT_STEPS = ("uber_tables", "storm_tables")
STEPS_NEEDING_REFERENCE = ("align", "locus_read_info", "length_loss_factors")

# Read layout: fixed sequences found within 4 bases of their nominal start, tag slices,
# and where the genomic sequence begins.
R1_FIXED, R1_FIXED_START = "ACCCTCCA", 15
R2_FIXED, R2_FIXED_START = "GTTGGATG", 0
MAX_OFFSET = 5
R1_DNA_START, R2_DNA_START = 47, 42
R1_SAMPLE_TAG, R2_SAMPLE_TAG = (31, 47), (26, 42)
R2_VARIETAL_TAG = (16, 26)
R1_LINEAR_TAG = (0, 15)
MIN_READ_LENGTH = 120

# Control molecules: group start sequences, barcodes on read 2, and positions.
CONTROL_STARTS_R1 = ("CTACATACTCCAACA", "CCATTTAATCTCCCA", "TCCCAACTCTCATTT", "ACCCACACAACAATA")
CONTROL_STARTS_R2 = ("GTTAAGGTAGATGGA", "GGATGGTTTAGAAGA", "GTAGGTGGAAGAAAT", "AGTGTAGGAGGTTTT")
CONTROL_BARCODES_R2 = (("TGTGTTGAGGGTGGT", "TGGGTGGAGAAGATG", "GGTGGGTAAGTTTGA", "GAGGTTTTTGTGGAT"),
                       ("TGGAAGAGTGGTATG", "ATGAGGAGTAAGGTG", "TAGGTGAGGAGTGAG", "GAGGTGTGAGAATAG"),
                       ("GTGTTAGGAAGGAGT", "AGTTTGGTTGGTAAG", "TGAAGAGTGTGAGTT", "AAGAGGGAATAAGGA"),
                       ("TTGGGATGAAGGGTA", "GAAAGGAAGTGATGT", "GGTATGATTAGGGAG", "AGTAGGGTGTAGTGT"))
CONTROL_START_POSITIONS_R1 = (R1_DNA_START, 31, 31, 31)
CONTROL_START_POSITIONS_R2 = (R2_DNA_START, 16, 16, 16)
CONTROL_BARCODE_POSITION_R2, CONTROL_TAG_POSITION_R2 = 91, 75
CONTROL_HEADER = ("read.id", "fastq.read.id", "cm.group", "cm.number", "cm.insert.tag", "cm.varietal.tag",
                  "cm.linear.tag", "read1.seq", "read2.seq")

CONVERSIONS = {"CTGA": (str.maketrans("C", "T"), str.maketrans("G", "A")),
               "GACT": (str.maketrans("G", "A"), str.maketrans("C", "T"))}
GENOME_CONVERSIONS = {"CT": str.maketrans("Cc", "Tt"), "GA": str.maketrans("Gg", "Aa")}
ALIGNMENTS = ("GACT_CT", "GACT_GA", "CTGA_CT", "CTGA_GA")   # <read conversion>_<genome>, in merge order
BOWTIE2_OPTIONS = ("-p", "7", "-3", "0", "-5", "0", "-X", "1200", "--reorder", "--sensitive-local")
PRIMARY_ONLY = ("-F", "256", "-F", "512", "-F", "1024", "-F", "2048")
COMPLEMENT = str.maketrans("ACGTNacgtn", "TGCANtgcan")
UPPER_COMPLEMENT = str.maketrans("ACGT", "TGCA")

FLANK_LENGTH, SHORT_FLANK_LENGTH = 20, 10
LOCUS_WINDOW = 1000
# Retain the on-disk field name so resumed runs can read existing per-locus files.
OFF_PATTERN_COLUMN = "unkosher"
READ_INFO_COLUMNS = ("sample_tag", "template_tag", "copy_tag", "chrom", "start", "length", "pind", "ms_type",
                     "read_assign", "msl", "ms_seq", "ms_qual", "max_one", "max_two", "max_repeat", "c_count",
                     "t_count", OFF_PATTERN_COLUMN)
LOCUS_INFO_COLUMNS = ("sample.name", "panel.number", "templates", "templates.ge2", "mean.template.count")

MAX_RESIDUAL_REPEAT = 5
MIN_DISRUPTION_COUNT = 10
MIN_DISRUPTION_RATIO = 0.15
MOST_COMMON_COLUMNS = ("sample_tag", "start", "length", "read_assign", "msl", "ms_seq", "max_repeat", "c_count",
                       "t_count", OFF_PATTERN_COLUMN)
TEMPLATE_COLUMNS = (("pind", "ms_type", "sample_tag", "template_tag", "template_blacklist", "read_count",
                     "copy_count", "copy_count_clean", "chrom", "start", "length", "read_assign", "msl",
                     "msl_read_purity", "ms_seq", "max_repeat", "c_count", "t_count", OFF_PATTERN_COLUMN, "disrupted")
                    + tuple(f"{column}_rcount" for column in MOST_COMMON_COLUMNS)
                    + ("fc_blacklist", "fc_read_count", "fc_msl_len", "fc_msl_count"))

MIN_COPY_COUNT = 1
MAX_OFF_PATTERN_BASES = 4
MIN_MSL_READ_PURITY = 0.95

LENGTH_LOSS_READ_PAIRS = 1_000_000
MAX_REPEAT_LENGTH = 100
MIN_FLANK, MAX_FLANK = 10, 20
MIN_CONVERSION, MAX_CONVERSION = 0.15, 0.85
MIN_FILTERED_LENGTH = 10
SIMULATIONS = 10_000
SEED_STRIDE = 1000
LOG_READ_LENGTHS = 150



@dataclass(frozen=True)
class Library:
    """One manifest row with its paths."""

    sample: str
    directory: Path
    fastq1: Path
    fastq2: Path

    def path(self, suffix: str) -> Path:
        """``<directory>/<sample><suffix>``."""
        return self.directory / f"{self.sample}{suffix}"


# ==============================================================================
# Shared helpers
# ==============================================================================

def tab_line(values) -> str:
    """Tab-joined ``str`` of each value."""
    return "\t".join(map(str, values))


def hamming(first: str, second: str) -> int:
    """Mismatches between two strings over the length of the shorter."""
    return sum(map(operator.ne, first, second))


def reverse_complement(sequence: str) -> str:
    """Reverse complement (A, C, G, T, N in either case)."""
    return sequence.translate(COMPLEMENT)[::-1]


def read_fastq(path: Path):
    """Yield the four stripped lines of each record of a gzipped FASTQ."""
    with gzip.open(path, "rt") as handle:
        while True:
            record = [handle.readline() for _ in range(4)]
            if not record[3]:
                return
            yield [line.rstrip() for line in record]


def longest_repeat(sequence, step: int) -> int:
    """Longest run of identical consecutive units of ``step`` elements."""
    units = (tuple(sequence[i:i + step]) for i in range(0, len(sequence), step))
    return max((sum(1 for _ in run) for _, run in groupby(units)), default=0)


def longest_mono_or_di_repeat(sequence) -> tuple[int, int]:
    """Longest mononucleotide and dinucleotide repeat (in units)."""
    return longest_repeat(sequence, 1), max(longest_repeat(sequence, 2), longest_repeat(sequence[1:], 2))


def near_duplicates(counts: Counter) -> set:
    """Tags one substitution away from a tag at least as common, found in order of count."""
    duplicates = set()
    if not counts:
        return duplicates
    seen = [{} for _ in range(len(next(iter(counts))))]
    for tag, count in counts.most_common():
        for i, seen_at in enumerate(seen):
            reduced = tag[:i] + tag[i + 1:]
            if reduced in seen_at:
                if seen_at[reduced] >= count:
                    duplicates.add(tag)
            else:
                seen_at[reduced] = count
    return duplicates


def load_panel() -> pd.DataFrame:
    """The locus panel, one row per locus."""
    return pd.read_csv(PANEL_PATH, sep="\t", index_col=0)


def run(command: list[str], **kwargs) -> None:
    """Run an external command, raising on failure."""
    subprocess.run(command, check=True, **kwargs)


# ==============================================================================
# Tag parsing and read conversion
# ==============================================================================

def find_offset(sequence: str, fixed: str, start: int) -> int | None:
    """Shift (0-4) at which ``fixed`` appears with at most one mismatch, or None."""
    for offset in range(MAX_OFFSET):
        if hamming(sequence[start + offset:start + offset + len(fixed)], fixed) <= 1:
            return offset
    return None


def control_molecule(seq1: str, seq2: str, offset1: int, offset2: int) -> tuple | None:
    """Group, number and tags of a control molecule, or None for a sample read.

    Returns
    -------
    tuple or None
        (group, number, insert_tag, varietal_tag, linear_tag), with number -1 when the
        group matched but the barcode did not.
    """
    if len(seq1) <= 100 or len(seq2) <= 100:
        return None
    for group in range(4):
        start1 = offset1 + CONTROL_START_POSITIONS_R1[group]
        start2 = offset2 + CONTROL_START_POSITIONS_R2[group]
        if (hamming(seq1[start1:start1 + 15], CONTROL_STARTS_R1[group]) < 2
                and hamming(seq2[start2:start2 + 15], CONTROL_STARTS_R2[group]) < 2):
            break
    else:
        return None
    number, insert_tag = -1, ""
    if len(seq2) > 129:
        barcode_start = start2 + CONTROL_BARCODE_POSITION_R2
        for candidate, barcode in enumerate(CONTROL_BARCODES_R2[group]):
            if hamming(seq2[barcode_start:barcode_start + 15], barcode) < 2:
                number = candidate
                insert_start = start2 + CONTROL_TAG_POSITION_R2
                insert_tag = seq2[insert_start:insert_start + 16]
                break
    varietal_tag = seq2[offset2 + 16:offset2 + 26] if group == 0 else "NA"
    return group, number, insert_tag, varietal_tag, seq1[offset1:offset1 + 15]


def parse_tags(library: Library) -> None:
    """Split control molecules from sample reads and move the sample reads' tags into their names.

    Writes the trimmed sample reads (``_R1_001.parsed.fastq.gz``, ``_R2_001.parsed.fastq.gz``),
    a table of control molecules (``.control.info.txt.gz``) and the new and the sequencer's
    name of each kept read (``.parsed.info.txt.gz``). Read pairs shorter than 120 bases are dropped.
    """
    outputs = [gzip.open(library.path(suffix), "wt", compresslevel=6) for suffix in
               ("_R1_001.parsed.fastq.gz", "_R2_001.parsed.fastq.gz", ".control.info.txt.gz", ".parsed.info.txt.gz")]
    out1, out2, controls, names = outputs
    controls.write(tab_line(CONTROL_HEADER) + "\n")
    for index, (record1, record2) in enumerate(zip(read_fastq(library.fastq1), read_fastq(library.fastq2))):
        read_number = 4 * (index + 1)
        seq1, seq2 = record1[1], record2[1]
        offset1 = find_offset(seq1, R1_FIXED, R1_FIXED_START)
        offset2 = find_offset(seq2, R2_FIXED, R2_FIXED_START)
        usable = offset1 is not None and offset2 is not None
        if not usable:
            offset1 = offset2 = 0
        control = control_molecule(seq1, seq2, offset1, offset2)
        if control is not None:
            group, number, insert_tag, varietal_tag, linear_tag = control
            if number > -1 and insert_tag:
                controls.write(tab_line([f"r{read_number}", record1[0].split()[0], group, number, insert_tag,
                                         varietal_tag, linear_tag, seq1, seq2]) + "\n")
            continue
        if not usable or len(seq1) < MIN_READ_LENGTH or len(seq2) < MIN_READ_LENGTH:
            continue
        sample_tag = (f"NA.{seq1[offset1 + R1_SAMPLE_TAG[0]:offset1 + R1_SAMPLE_TAG[1]]}"
                      f".{seq2[offset2 + R2_SAMPLE_TAG[0]:offset2 + R2_SAMPLE_TAG[1]]}")
        varietal_tag = seq2[offset2 + R2_VARIETAL_TAG[0]:offset2 + R2_VARIETAL_TAG[1]]
        linear_tag = seq1[offset1 + R1_LINEAR_TAG[0]:offset1 + R1_LINEAR_TAG[1]]
        name = f"r{read_number}_{sample_tag}_{varietal_tag}_{linear_tag}"
        start1, start2 = R1_DNA_START + offset1, R2_DNA_START + offset2
        out1.write(f"@{name}\n{seq1[start1:]}\n{record1[2]}\n{record1[3][start1:]}\n")
        out2.write(f"@{name}\n{seq2[start2:]}\n{record2[2]}\n{record2[3][start2:]}\n")
        names.write(f"{name}\t{record1[0].split()[0][1:]}\n")
    for handle in outputs:
        handle.close()


def convert_reads(library: Library) -> None:
    """Convert the parsed reads in silico, both ways.

    ``CTGA``: read 1 C>T and read 2 G>A; ``GACT``: read 1 G>A and read 2 C>T.
    """
    for conversion, (table1, table2) in CONVERSIONS.items():
        with (gzip.open(library.path(f"_R1_001.parsed_{conversion}.fastq.gz"), "wt", compresslevel=6) as out1,
              gzip.open(library.path(f"_R2_001.parsed_{conversion}.fastq.gz"), "wt", compresslevel=6) as out2):
            for record1, record2 in zip(read_fastq(library.path("_R1_001.parsed.fastq.gz")),
                                        read_fastq(library.path("_R2_001.parsed.fastq.gz"))):
                record1[1], record2[1] = record1[1].translate(table1), record2[1].translate(table2)
                out1.write("\n".join(record1) + "\n")
                out2.write("\n".join(record2) + "\n")


# ==============================================================================
# Alignment
# ==============================================================================

def build_indexes(reference: Path, index_dir: Path, threads: int) -> None:
    """Build the bowtie2 indexes of the C>T and G>A converted genome."""
    index_dir.mkdir(parents=True, exist_ok=True)
    for genome, table in GENOME_CONVERSIONS.items():
        converted = index_dir / f"hg38.{genome}.fa"
        with open(reference) as source, open(converted, "w") as target:
            for line in source:
                target.write(line if line.startswith(">") else line.translate(table))
        run(["bowtie2-build", "--threads", str(threads), "-f", str(converted), str(index_dir / f"hg38_{genome}")])


def indexes_exist(index_dir: Path) -> bool:
    """True when both converted-genome indexes are in ``index_dir``."""
    return all((index_dir / f"hg38_{genome}.1.bt2").exists() or (index_dir / f"hg38_{genome}.1.bt2l").exists()
               for genome in GENOME_CONVERSIONS)


def align(library: Library, index_dir: Path) -> None:
    """Align both converted read sets to both converted genomes (``.<alignment>.bowtie2pe.bam``)."""
    for alignment in ALIGNMENTS:
        conversion, genome = alignment.split("_")
        with open(library.path(f".{alignment}.stderr"), "w") as log:
            bowtie2 = subprocess.Popen(
                ["bowtie2", *BOWTIE2_OPTIONS, "-x", str(index_dir / f"hg38_{genome}"),
                 "-1", str(library.path(f"_R1_001.parsed_{conversion}.fastq.gz")),
                 "-2", str(library.path(f"_R2_001.parsed_{conversion}.fastq.gz"))],
                stdout=subprocess.PIPE, stderr=log)
            run(["samtools", "view", "-Sbho", str(library.path(f".{alignment}.bowtie2pe.bam")), "-"],
                stdin=bowtie2.stdout)
            bowtie2.stdout.close()
            if bowtie2.wait():
                raise RuntimeError(f"bowtie2 failed, see {log.name}")


def mapping_score(read1: list[str], read2: list[str]) -> tuple[int, int, int, int]:
    """(proper pair, mapped reads, summed AS, summed NM) of a read pair; higher is better."""
    flag = int(read1[1])
    mapped = [not flag & 4, not flag & 8]
    score = [bool(flag & 2), sum(mapped), 0, 0]
    for read, is_mapped in zip((read1, read2), mapped):
        if not is_mapped:
            continue
        for slot, key in ((2, "AS"), (3, "NM")):
            value = next((field[5:] for field in read[11:] if field[:2] == key), None)
            if value is not None:
                score[slot] += int(value)
    return tuple(score)


def merge_alignments(library: Library) -> None:
    """Keep the best of the four alignments of each read pair, then sort and index.

    The best alignment has, in order of priority, a proper pair, more mapped reads, a
    higher summed AS and a higher summed NM; ties keep the earlier alignment. The
    unconverted read sequence replaces the aligned one, and the conversion and the three
    tags are added as ZM, ZN, ZO and ZP.
    """
    merged, ordered = library.path(".bowtie2pe.merger.bam"), library.path(".bowtie2pe.merger.sorted.bam")
    bams = {alignment: str(library.path(f".{alignment}.bowtie2pe.bam")) for alignment in ALIGNMENTS}
    header = subprocess.run(["samtools", "view", "-H", bams["CTGA_CT"]], check=True, capture_output=True,
                            text=True).stdout
    readers = {alignment: subprocess.Popen(["samtools", "view", *PRIMARY_ONLY, bam], stdout=subprocess.PIPE,
                                           text=True) for alignment, bam in bams.items()}
    writer = subprocess.Popen(["samtools", "view", "-Sbho", str(merged), "-"], stdin=subprocess.PIPE, text=True)
    writer.stdin.write("".join(line.rstrip() + "\n" for line in header.splitlines()))
    for record1, record2 in zip(read_fastq(library.path("_R1_001.parsed.fastq.gz")),
                                read_fastq(library.path("_R2_001.parsed.fastq.gz"))):
        name = record1[0][1:]
        if record2[0][1:] != name:
            raise ValueError(f"{library.sample}: read 2 {record2[0]} does not match read 1 {name}")
        best = None
        for alignment, reader in readers.items():
            pair = [reader.stdout.readline().rstrip().split("\t") for _ in range(2)]
            if int(pair[0][1]) & 128:
                pair.reverse()
            if pair[0][0] != name or pair[1][0] != name:
                raise ValueError(f"{library.sample}: {alignment} read {pair[0][0]} does not match {name}")
            score = mapping_score(*pair)
            if best is None or score > best[0]:
                best = (score, alignment, pair)
        _, alignment, pair = best
        short_name, sample_tag, varietal_tag, linear_tag = name.split("_")
        for fields, sequence in zip(pair, (record1[1], record2[1])):
            fields[0] = short_name
            fields[9] = sequence.translate(UPPER_COMPLEMENT)[::-1] if int(fields[1]) & 16 else sequence
            fields += [f"ZM:Z:{alignment}", f"ZN:Z:{sample_tag}", f"ZO:Z:{varietal_tag}", f"ZP:Z:{linear_tag}"]
            writer.stdin.write("\t".join(fields) + "\n")
    writer.stdin.close()
    if any(reader.stdout.readline() for reader in readers.values()):
        for reader in readers.values():
            reader.kill()
        raise ValueError(f"{library.sample}: the alignments have more reads than the parsed FASTQ")
    for process in (writer, *readers.values()):
        if process.wait():
            raise RuntimeError(f"{library.sample}: samtools failed while merging")
    run(["samtools", "sort", "-o", str(ordered), str(merged)])
    run(["samtools", "index", str(ordered)])


# ==============================================================================
# Reads and templates at the panel loci
# ==============================================================================

def bisulfite_mismatches(reference: str, read: str, from_letter: str, to_letter: str) -> int:
    """Mismatches between a reference and a converted read, not counting possible conversions."""
    return sum(1 for x, y in zip(reference, read) if x != y and x != from_letter and y != to_letter)


def find_repeat(sequence: str, quality: str, flanks: dict, start_offset: int, end_offset: int) -> tuple | None:
    """Locate the repeat between the two flanks in a read.

    Both flanks are searched in the converted alphabet (one mismatch allowed). When only one
    is found, the inner 10 bases of the other must match exactly.

    Returns
    -------
    tuple or None
        (repeat sequence, repeat quality), or None when the flanks are not found in order.
    """
    from_letter, to_letter = flanks["from"], flanks["to"]
    converted = sequence.replace(from_letter, to_letter)
    K, K2 = FLANK_LENGTH, SHORT_FLANK_LENGTH
    left = right = -1
    for index in range(len(converted) - K + 1):
        kmer = converted[index:index + K]
        if (hamming(kmer, flanks["left_converted"]) <= 1
                and bisulfite_mismatches(flanks["left"], kmer, from_letter, to_letter) <= 1):
            if left == -1:
                left = index
            if right != -1:
                return None
        if (hamming(kmer, flanks["right_converted"]) <= 1
                and bisulfite_mismatches(flanks["right"], kmer, from_letter, to_letter) <= 1):
            right = index
            if left != -1:
                break
    if left != -1 and right != -1:
        start, end = left + K - start_offset, right - end_offset
        return sequence[start:end], quality[start:end]
    if left == -1 and right == -1:
        return None
    for index in range(len(converted) - K2 + 1):
        kmer = converted[index:index + K2]
        if right != -1:
            if index > right - K2:
                return None
            if kmer == flanks["left_short_converted"] and bisulfite_mismatches(
                    flanks["left_short"], kmer, from_letter, to_letter) == 0:
                start, end = index + K2 - start_offset, right - end_offset
                return sequence[start:end], quality[start:end]
        if left != -1:
            if index < left + K:
                continue
            if kmer == flanks["right_short_converted"] and bisulfite_mismatches(
                    flanks["right_short"], kmer, from_letter, to_letter) == 0:
                start, end = left + K - start_offset, index - end_offset
                return sequence[start:end], quality[start:end]
    return None


def off_pattern_base_count(sequence: str, repeat_type: str) -> int:
    """Count bases outside the expected repeat pattern after partial conversion.

    C repeats allow C or T. AC repeats alternate A with C or T in the inferred phase.
    """
    if repeat_type == "C":
        return len(sequence) - sequence.count("C") - sequence.count("T")
    even, odd = Counter(sequence[0::2]), Counter(sequence[1::2])
    adenine, other = (even, odd) if even["A"] > odd["A"] else (odd, even)
    return (sum(adenine.values()) - adenine["A"]) + (sum(other.values()) - other["C"] - other["T"])


def locus_reads(bam: pysam.AlignmentFile, fasta: pysam.FastaFile, locus: int, row) -> list[list]:
    """One row per proper read pair that spans the locus repeat, in order of start and fragment length."""
    start, end = row.start_38 + row.start_offset, row.stop_38 + row.end_offset
    reference = fasta.fetch(reference=row.chr, start=start - FLANK_LENGTH, end=end + FLANK_LENGTH).upper()
    from_letter, to_letter = ("C", "T") if row.strand == "+" else ("G", "A")
    left, right = reference[:FLANK_LENGTH], reference[-FLANK_LENGTH:]
    left_converted, right_converted = left.replace(from_letter, to_letter), right.replace(from_letter, to_letter)
    flanks = {"from": from_letter, "to": to_letter, "left": left, "right": right,
              "left_converted": left_converted, "right_converted": right_converted,
              "left_short": left[-SHORT_FLANK_LENGTH:], "right_short": right[:SHORT_FLANK_LENGTH],
              "left_short_converted": left_converted[-SHORT_FLANK_LENGTH:],
              "right_short_converted": right_converted[:SHORT_FLANK_LENGTH]}
    window = (row.chr, start - LOCUS_WINDOW, end + LOCUS_WINDOW)

    repeats = defaultdict(lambda: [None, None])
    for read in bam.fetch(*window):
        sequence, quality = read.query_sequence, pysam.qualities_to_qualitystring(read.query_qualities)
        found = (find_repeat(sequence, quality, flanks, row.start_offset, row.end_offset)
                 or find_repeat(reverse_complement(sequence), quality[::-1], flanks, row.start_offset,
                                row.end_offset))
        if found is not None:
            repeats[read.query_name][int(read.is_read2)] = found
    pairs = defaultdict(lambda: [None, None])
    for read in bam.fetch(*window):
        if read.query_name in repeats and read.is_proper_pair:
            pairs[read.query_name][int(read.is_read2)] = read

    rows = []
    for name, found in repeats.items():
        if name not in pairs:
            continue
        reads = [read for read in pairs[name] if read is not None]
        assignment = (found[0] is not None) + 2 * (found[1] is not None)
        found = [repeat for repeat in found if repeat is not None]
        if len(found) == 2:
            if len(found[0][0]) != len(found[1][0]):
                continue
            quality_sums = [sum(map(ord, quality)) for _, quality in found]
            repeat, quality = found[quality_sums.index(max(quality_sums))]
        else:
            repeat, quality = found[0]
        if row.strand == "-":
            repeat, quality = reverse_complement(repeat), quality[::-1]
        max_one, max_two = longest_mono_or_di_repeat(repeat)
        rows.append([reads[0].get_tag("ZN"), reads[0].get_tag("ZO"), reads[0].get_tag("ZP"),
                     reads[0].reference_name, min(read.reference_start for read in reads),
                     max(read.template_length for read in reads), locus, row.type, assignment, len(repeat), repeat,
                     quality, max_one, max_two, max(max_one, max_two), repeat.count("C"), repeat.count("T"),
                     off_pattern_base_count(repeat, row.type)])
    rows.sort(key=lambda values: (values[4], values[5]))
    return rows


def locus_read_info(library: Library, reference: Path) -> None:
    """Write the reads at each panel locus (``.read_info/``) and a per-locus summary (``.locus_info.txt``)."""
    directory = library.path(".read_info")
    directory.mkdir(exist_ok=True)
    summaries = []
    with pysam.AlignmentFile(str(library.path(".bowtie2pe.merger.sorted.bam"))) as bam, \
            pysam.FastaFile(str(reference)) as fasta:
        for locus, row in enumerate(load_panel().itertuples()):
            rows = locus_reads(bam, fasta, locus, row)
            with open(directory / f"{library.sample}.read_info.{locus:04d}.txt", "w") as handle:
                handle.write(tab_line(READ_INFO_COLUMNS) + "\n" + "\n".join(map(tab_line, rows)) + "\n")
            copies = Counter((values[4], values[5]) for values in rows).values()
            summaries.append([library.sample, locus, len(copies), sum(count > 1 for count in copies),
                              np.mean(list(copies)) if copies else 0])
    library.path(".locus_info.txt").write_text(
        tab_line(LOCUS_INFO_COLUMNS) + "\n" + "\n".join(map(tab_line, summaries)) + "\n")


def split_by_start_and_end(starts_ends: list[tuple[int, int]]) -> tuple[np.ndarray, int]:
    """Split one template tag's reads into templates by fragment start and end.

    In order of count, a (start, end) becomes a new template unless a more common one has a
    start or end within one base; such reads get -1.

    Returns
    -------
    tuple of (numpy.ndarray, int)
        Template index of each read, and the number of templates.
    """
    taken_starts, taken_ends, template_of = {}, {}, {}
    templates = 0
    for (start, end), count in Counter(starts_ends).most_common():
        if taken_starts.get(start, -1) >= count or taken_ends.get(end, -1) >= count:
            template_of[(start, end)] = -1
            continue
        template_of[(start, end)] = templates
        templates += 1
        for shift in (-1, 0, 1):
            taken_starts[start + shift] = count
            taken_ends[end + shift] = count
    return np.array([template_of[pair] for pair in starts_ends]), templates


def call_template(reads: pd.DataFrame, template_tag: str, tag_duplicates: set) -> list:
    """One template's row: most common values, copy (linear) tag statistics and the disruption call."""
    first = reads.iloc[0]
    template = {"chrom": first["chrom"], "pind": first["pind"], "ms_type": first["ms_type"]}
    for column in MOST_COMMON_COLUMNS:
        template[column], template[f"{column}_rcount"] = Counter(reads[column]).most_common(1)[0]
    copy_counts = Counter(reads.copy_tag)
    copy_tags, read_counts = zip(*copy_counts.most_common())
    copy_duplicates = near_duplicates(copy_counts)
    duplicate_flags = [int(tag in copy_duplicates) for tag in copy_tags]
    lengths = [list(zip(*Counter(reads.msl[reads.copy_tag == tag]).most_common())) for tag in copy_tags]
    c_count, t_count = template["c_count"], template["t_count"]
    converted = c_count + t_count
    template.update(
        template_tag=template_tag, template_blacklist=int(template_tag in tag_duplicates), read_count=len(reads),
        copy_count=len(duplicate_flags), copy_count_clean=len(duplicate_flags) - sum(duplicate_flags),
        msl_read_purity=template["msl_rcount"] / float(len(reads)),
        disrupted=int(template["max_repeat"] <= MAX_RESIDUAL_REPEAT
                      and (converted <= MIN_DISRUPTION_COUNT or (c_count >= MIN_DISRUPTION_RATIO * converted
                                                                 and t_count >= MIN_DISRUPTION_RATIO * converted))),
        fc_blacklist=";".join(map(str, duplicate_flags)), fc_read_count=";".join(map(str, read_counts)),
        fc_msl_len=";".join(",".join(map(str, length)) for length, _ in lengths),
        fc_msl_count=";".join(",".join(map(str, count)) for _, count in lengths))
    return [template[column] for column in TEMPLATE_COLUMNS]


def template_info(library: Library) -> None:
    """Group each locus's reads into templates and call each template (``.template_info/``).

    Reads sharing a template tag are split into templates by fragment start and end. A
    template is disrupted (usable) when its longest residual repeat is at most 5 and, with
    more than 10 C+T bases, at least 15% of them are C and at least 15% are T.
    """
    directory = library.path(".template_info")
    directory.mkdir(exist_ok=True)
    for locus in range(len(load_panel())):
        reads = pd.read_csv(library.path(".read_info") / f"{library.sample}.read_info.{locus:04d}.txt", sep="\t")
        reads = reads[reads.msl > 0]
        tag_counts = Counter(reads.template_tag)
        tag_duplicates = near_duplicates(tag_counts)
        rows_by_tag = reads.groupby("template_tag", sort=False).indices
        templates = []
        for tag, _ in tag_counts.most_common():
            tag_reads = reads.iloc[rows_by_tag[tag]]
            template_index, count = split_by_start_and_end(
                list(zip(tag_reads.start, tag_reads.start + tag_reads.length)))
            templates += [call_template(tag_reads[template_index == index], tag, tag_duplicates)
                          for index in range(count)]
        with open(directory / f"{library.sample}.template_info.{locus:04d}.txt", "w") as handle:
            handle.write(tab_line(TEMPLATE_COLUMNS) + "\n" + "\n".join(map(tab_line, templates)) + "\n")


def count_lengths(library: Library) -> None:
    """Count usable templates by repeat length at each locus (``.length_counts.txt``).

    A template is usable when it is disrupted, not a near-duplicate template tag, has at
    least one clean copy tag, at most 4 bases outside the repeat pattern and a read purity of at least 0.95.
    """
    lines = []
    for locus in range(len(load_panel())):
        templates = pd.read_csv(library.path(".template_info") / f"{library.sample}.template_info.{locus:04d}.txt",
                                sep="\t")
        usable = ((templates.template_blacklist == 0) & (templates.copy_count_clean >= MIN_COPY_COUNT)
                  & (templates[OFF_PATTERN_COLUMN] <= MAX_OFF_PATTERN_BASES)
                  & (templates.msl_read_purity >= MIN_MSL_READ_PURITY)
                  & (templates.disrupted == 1))
        counts = Counter(templates.msl[usable])
        lines.append(f"{locus}\t" + ";".join(f"{length},{count}" for length, count in counts.items()) + "\n")
    library.path(".length_counts.txt").write_text("".join(lines))


# ==============================================================================
# Length-loss factors
# ==============================================================================

def conversion_rate(library: Library, reference: Path) -> float:
    """Fraction of reference C (G on the other strand) read as T (A), over all mapped reads.

    Writes ``total, bases, converted, rate`` to ``.conversion_rate.txt``.
    """
    bases = converted = 0
    chromosome, sequence = None, ""
    with pysam.AlignmentFile(str(library.path(".bowtie2pe.merger.sorted.bam"))) as bam, \
            pysam.FastaFile(str(reference)) as fasta:
        for read in bam.fetch():
            if read.is_unmapped:
                continue
            if read.reference_name != chromosome:
                chromosome = read.reference_name
                sequence = fasta.fetch(chromosome).upper()
            unconverted_base, converted_base = ("C", "T") if read.is_read1 == read.is_reverse else ("G", "A")
            query = read.query_sequence
            for query_position, reference_position in read.get_aligned_pairs(matches_only=True):
                if sequence[reference_position] == unconverted_base:
                    base = query[query_position]
                    bases += base in (unconverted_base, converted_base)
                    converted += base == converted_base
    rate = converted / bases
    library.path(".conversion_rate.txt").write_text(tab_line(["total", bases, converted, rate]) + "\n")
    return rate


def passes_disruption_filter(states: list[int], min_length: int) -> bool:
    """True when a simulated repeat would be called disrupted.

    ``states`` holds 1 for a converted and 0 for an unconverted base (with 2 as the fixed
    base of a dinucleotide unit).
    """
    converted = [state for state in states if state != 2]
    length = len(converted)
    in_range = length <= min_length or MIN_CONVERSION <= sum(converted) / length <= MAX_CONVERSION
    return max(longest_mono_or_di_repeat(states)) <= MAX_RESIDUAL_REPEAT and in_range


def simulate_disruption(length: int, rate: float, seed: int) -> tuple[int, int]:
    """Simulated mono- and dinucleotide repeats of ``length`` units that pass the disruption filter."""
    rng = random.Random(seed * SEED_STRIDE + length)
    mono = di = 0
    for _ in range(SIMULATIONS):
        mono += passes_disruption_filter([int(rng.random() < rate) for _ in range(length)], MIN_FILTERED_LENGTH)
        units = [int(rng.random() < rate) for _ in range(length)]
        di += passes_disruption_filter([value for unit in units for value in (unit, 2)], MIN_FILTERED_LENGTH)
    return mono, di


def length_loss_factors(library: Library, reference: Path, seed: int) -> None:
    """Relative chance that a template of each repeat length is observed and called (``_normalization.txt``).

    The factor is the fraction of simulated repeats (at the library's conversion rate) that
    pass the disruption filter, times the relative number of read placements, given the
    library's read lengths, that cover the repeat with 10-20 bases of flank on each side.
    """
    rate = conversion_rate(library, reference)
    read_lengths1, read_lengths2 = Counter(), Counter()
    pairs = zip(read_fastq(library.path("_R1_001.parsed.fastq.gz")), read_fastq(library.path("_R2_001.parsed.fastq.gz")))
    for count, (record1, record2) in enumerate(pairs, start=1):
        read_lengths1[len(record1[1])] += 1
        read_lengths2[len(record2[1])] += 1
        if count >= LENGTH_LOSS_READ_PAIRS:
            break
    read_lengths = read_lengths1 + read_lengths2
    total = sum(read_lengths.values())
    repeat_lengths = np.arange(MAX_REPEAT_LENGTH)
    coverage = np.zeros(MAX_REPEAT_LENGTH)
    for read_length, weight in read_lengths.items():
        placements = np.maximum(read_length - repeat_lengths - MIN_FLANK - MAX_FLANK + 1, 0)
        coverage += (weight / total) * (np.minimum(placements, MAX_FLANK - MIN_FLANK) + placements)
    coverage /= coverage[0]
    mono, di = zip(*(simulate_disruption(length, rate, seed) for length in range(MAX_REPEAT_LENGTH)))
    mono_norm = np.array(mono) / SIMULATIONS * coverage
    di_norm = np.repeat(di, 2)[:MAX_REPEAT_LENGTH] / SIMULATIONS * coverage
    library.path("_normalization.txt").write_text(
        "MSL\tmono_norm\tdi_norm\n" + "".join(f"{tab_line([i, m, d])}\n" for i, (m, d) in enumerate(zip(mono_norm, di_norm))))
    library.path("_normalization.log").write_text(
        f"mutation rate {rate}\nread length\tread_1\tread_2\n"
        + "".join(f"{i}\t{read_lengths1[i]}\t{read_lengths2[i]}\n" for i in range(LOG_READ_LENGTHS)))


# ==============================================================================
# Cohort tables
# ==============================================================================

def build_uber_tables(manifest: pd.DataFrame, out: Path) -> None:
    """Gather the length counts and length-loss factors of all libraries into three tables (``uber/``)."""
    uber = out / "uber"
    uber.mkdir(parents=True, exist_ok=True)
    counts, mono, di = {}, {}, {}
    for library in libraries(manifest, out):
        lines = library.path(".length_counts.txt").read_text().splitlines()
        counts[library.sample] = [(line.rstrip().split("\t") + ["None"])[1] for line in lines]
        factors = [line.rstrip().split("\t") for line in library.path("_normalization.txt").read_text().splitlines()[1:]]
        mono[library.sample] = [row[1] for row in factors]
        di[library.sample] = [row[2] for row in factors]
    for name, table in (("length_counts", counts), ("mono_norm", mono), ("di_norm", di)):
        rows = zip(*table.values())
        (uber / f"{name}.txt").write_text(
            "locus.number\t" + "\t".join(table) + "\n" + "".join(f"{i}\t" + "\t".join(row) + "\n"
                                                                for i, row in enumerate(rows)))


def parse_length_counts(cell: str) -> Counter:
    """``length,count;...`` (or ``None``) to a Counter."""
    if cell == "None":
        return Counter()
    return Counter(dict(tuple(map(int, item.split(","))) for item in cell.split(";")))


def format_length_counts(counts: Counter) -> str:
    """A Counter to ``length,count;...``."""
    return ";".join(f"{length},{count}" for length, count in counts.items())


def correct_counts(counts: list[Counter], is_mono: np.ndarray, mono: np.ndarray, di: np.ndarray) -> list[Counter]:
    """Divide each length's count by its length-loss factor and normalize each locus to fractions."""
    corrections = {kind: np.divide(1., factors, out=np.zeros_like(factors), where=factors != 0)
                   for kind, factors in ((True, mono), (False, di))}
    corrected = []
    for locus_counts, mono_locus in zip(counts, is_mono):
        correction = corrections[bool(mono_locus)]
        locus = Counter({length: correction[length] * count for length, count in locus_counts.items()})
        total = np.sum(list(locus.values()))
        corrected.append(Counter({length: value / total for length, value in locus.items()}))
    return corrected


def build_storm_tables(manifest: pd.DataFrame, out: Path) -> None:
    """Write the three count and correction tables and the library paths to ``storm_inputs/``."""
    target = out / "storm_inputs"
    target.mkdir(parents=True, exist_ok=True)
    uber = out / "uber"
    is_mono = load_panel().type.str.len().to_numpy() == 1
    with open(uber / "length_counts.txt") as handle:
        samples = handle.readline().strip().split("\t")[1:]
        counts = list(zip(*([parse_length_counts(cell) for cell in line.strip().split("\t")[1:]] for line in handle)))
    index = {sample: i for i, sample in enumerate(samples)}
    mono = pd.read_csv(uber / "mono_norm.txt", sep="\t", usecols=range(1, len(samples) + 1)).values.T
    di = pd.read_csv(uber / "di_norm.txt", sep="\t", usecols=range(1, len(samples) + 1)).values.T
    sample_of = {(row.patient_id, row.group): row.sample_id for row in manifest.itertuples()}
    patients = sorted(manifest.patient_id.unique())
    n_loci = len(counts[0])

    raw, corrected = {}, {}
    for patient in patients:
        for group in GROUPS:
            i = index[sample_of[(patient, group)]]
            raw[(patient, group)] = counts[i]
            corrected[(patient, group)] = correct_counts(counts[i], is_mono, mono[i], di[i])

    files = count_files()

    def write(name: str, header: list[str], rows) -> None:
        with open(target / name, "w") as handle:
            handle.write("\t".join(header) + "\n" + "".join(tab_line(row) + "\n" for row in rows))

    library_columns = [f"{patient}_{group}" for patient in patients for group in GROUPS]
    for name, table in ((files.counts, raw), (files.corrected, corrected)):
        write(name, ["loc_index"] + library_columns,
              ([locus] + [format_length_counts(table[(p, g)][locus]) for p in patients for g in GROUPS]
               for locus in range(n_loci)))
    write(files.factors, ["patient_id", "sample_type", "MSL", "mono_norm", "di_norm"],
          ([p, g, length, mono[index[sample_of[(p, g)]]][length], di[index[sample_of[(p, g)]]][length]]
           for p in patients for g in GROUPS for length in range(mono.shape[1])))
    write("library_paths.tsv", ["", "patient_id", "sample_type", "sample_name", "median_coverage",
                                "flowcell_path", "sequence_name", "correction_tag"],
          ([i, row.patient_id, row.group, row.sample_id, "NA", row.library_dir.rstrip("/") + "/", row.sample_id,
            f"{row.sample_id}_normalization.txt"] for i, row in enumerate(manifest.itertuples())))


# ==============================================================================
# Running
# ==============================================================================

def load_manifest(path: str, fastq_dir: str) -> pd.DataFrame:
    """Read and check the manifest; fill ``library_dir`` and resolve the FASTQ paths."""
    manifest = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)
    missing = [column for column in REQUIRED_COLUMNS if column not in manifest]
    if missing:
        sys.exit(f"{path}: missing column(s) {missing}")
    problems = [f"empty {column}" for column in REQUIRED_COLUMNS if (manifest[column] == "").any()]
    if manifest.sample_id.duplicated().any():
        problems.append(f"duplicate sample_id {manifest.sample_id[manifest.sample_id.duplicated()].tolist()}")
    if not manifest.group.isin(GROUPS).all():
        problems.append(f"group must be blood or tumor, found {sorted(set(manifest.group) - set(GROUPS))}")
    if problems:
        sys.exit(f"{path}: " + "; ".join(problems))
    if "library_dir" not in manifest:
        manifest["library_dir"] = ""
    manifest.loc[manifest.library_dir == "", "library_dir"] = manifest.flowcell_id
    for column in ("fastq1", "fastq2"):
        manifest[column] = [str(Path(fastq_dir, name).resolve()) for name in manifest[column]]
    return manifest


def check_fastqs(manifest: pd.DataFrame) -> None:
    """Exit when a FASTQ file of the manifest is missing."""
    absent = [path for path in pd.concat([manifest.fastq1, manifest.fastq2]) if not Path(path).is_file()]
    if absent:
        sys.exit(f"{len(absent)} FASTQ file(s) not found, e.g. {absent[:3]} (see --fastq-dir)")


def libraries(manifest: pd.DataFrame, out: Path) -> list[Library]:
    """The manifest rows as libraries."""
    return [Library(row.sample_id, out / row.library_dir, Path(row.fastq1), Path(row.fastq2))
            for row in manifest.itertuples()]


def run_library(library: Library, steps: list[str], reference: Path, index_dir: Path, seed: int) -> str | None:
    """Run the per-library steps of one library; return an error message or None."""
    library.directory.mkdir(parents=True, exist_ok=True)
    actions = {"parse_tags": lambda: parse_tags(library), "convert_reads": lambda: convert_reads(library),
               "align": lambda: align(library, index_dir), "merge_alignments": lambda: merge_alignments(library),
               "locus_read_info": lambda: locus_read_info(library, reference),
               "template_info": lambda: template_info(library), "count_lengths": lambda: count_lengths(library),
               "length_loss_factors": lambda: length_loss_factors(library, reference, seed)}
    for step in steps:
        done = library.path(f".{step}.done")
        if done.exists():
            print(f"[{library.sample}] {step}: done earlier", flush=True)
            continue
        try:
            actions[step]()
        except Exception as error:   # report and stop this library; the others continue
            return f"{library.sample} {step}: {type(error).__name__}: {error}"
        done.touch()
        print(f"[{library.sample}] {step}: done", flush=True)
    return None


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", required=True, help="library manifest (TSV)")
    parser.add_argument("--fastq-dir", default=".", help="directory of the FASTQ files in the manifest (default: .)")
    parser.add_argument("--out", required=True, help="output directory")
    parser.add_argument("--reference", help="hg38 FASTA, indexed with samtools faidx")
    parser.add_argument("--index-dir", help="bowtie2 indexes hg38_CT and hg38_GA; built here when missing")
    parser.add_argument("--workers", type=int, default=1, help="libraries processed in parallel (default: 1)")
    parser.add_argument("--seed", type=int, default=0, help="seed of the length-loss simulation (default: 0)")
    parser.add_argument("--steps", help="comma-separated subset of: " + ", ".join(LIBRARY_STEPS + COHORT_STEPS))
    parser.add_argument("--libraries", help="comma-separated sample_ids (default: all)")
    return parser.parse_args()


def main() -> int:
    args = parse_arguments()
    steps = args.steps.split(",") if args.steps else list(LIBRARY_STEPS + COHORT_STEPS)
    unknown = sorted(set(steps) - set(LIBRARY_STEPS + COHORT_STEPS))
    if unknown:
        sys.exit(f"unknown step(s) {unknown}")
    if any(step in STEPS_NEEDING_REFERENCE for step in steps) and not args.reference:
        sys.exit("--reference is needed for align, locus_read_info and length_loss_factors")
    if "align" in steps and not args.index_dir:
        sys.exit("--index-dir is needed for align")
    out = Path(args.out).resolve()
    manifest = load_manifest(args.manifest, args.fastq_dir)
    if args.libraries:
        wanted = args.libraries.split(",")
        missing = sorted(set(wanted) - set(manifest.sample_id))
        if missing:
            sys.exit(f"not in the manifest: {missing}")
        manifest = manifest[manifest.sample_id.isin(wanted)]
    if "parse_tags" in steps:
        check_fastqs(manifest)
    reference = Path(args.reference).resolve() if args.reference else None
    index_dir = Path(args.index_dir).resolve() if args.index_dir else None

    library_steps = [step for step in LIBRARY_STEPS if step in steps]
    if "align" in library_steps and not indexes_exist(index_dir):
        print(f"building bowtie2 indexes in {index_dir}", flush=True)
        build_indexes(reference, index_dir, max(1, args.workers))
    if library_steps:
        with ProcessPoolExecutor(max(1, args.workers)) as pool:
            jobs = [pool.submit(run_library, library, library_steps, reference, index_dir, args.seed)
                    for library in libraries(manifest, out)]
            errors = [job.result() for job in jobs if job.result()]
        if errors:
            print("FAILED\n  " + "\n  ".join(errors), file=sys.stderr)
            return 1

    if any(step in COHORT_STEPS for step in steps):
        groups = manifest.groupby("patient_id").group.apply(sorted)
        unpaired = groups[groups.apply(lambda found: found != list(GROUPS))]
        if len(unpaired):
            sys.exit(f"patients without exactly one blood and one tumor library: {list(unpaired.index[:10])}")
    if "uber_tables" in steps:
        build_uber_tables(manifest, out)
        print("[cohort] uber_tables: done", flush=True)
    if "storm_tables" in steps:
        build_storm_tables(manifest, out)
        print("[cohort] storm_tables: done", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
