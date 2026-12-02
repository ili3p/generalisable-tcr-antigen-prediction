use memmap2::MmapOptions;
use rayon::prelude::*;
use std::env;
use std::fs::File;
use std::io::Write;
use std::time::Instant;

const CDR1: &[u8] = b"MNHEY";
const CDR2_WT: &[u8] = b"SVGAGI";
const CDR2_C5: &[u8] = b"SVSVGM";
const CDR3_NT: &[u8] = b"CASS";
const CDR3_CT: &[u8] = b"GELFF";

fn main() -> std::io::Result<()> {
    std::fs::create_dir_all("csvs")?;


    let fwd_path = env::args()
        .nth(1)
        .expect("Please provide a forward read file.");
    let rev_path = env::args()
        .nth(2)
        .expect("Please provide a reverse read file.");

    let start_time = Instant::now();

    let fwd_file = File::open(fwd_path.clone()).expect("Failed to open forward file");
    let fwd_mmap = unsafe {
        MmapOptions::new()
            .map(&fwd_file)
            .expect("Failed to map fwd")
    };

    let rev_file = File::open(rev_path).expect("Failed to open reverse file");
    let rev_mmap = unsafe {
        MmapOptions::new()
            .map(&rev_file)
            .expect("Failed to map rev")
    };

    let (fwd_bounds, rev_bounds) = rayon::join(
        || get_record_bounds(&fwd_mmap),
        || get_record_bounds(&rev_mmap),
    );

    assert_eq!(
        fwd_bounds.len(),
        rev_bounds.len(),
        "FASTQ files must have the exact same number of lines!"
    );

    println!("Split finished in {:?}", start_time.elapsed());

    let seqs = fwd_bounds
        .par_iter()
        .zip(rev_bounds.par_iter())
        .fold(
            || Vec::<u8>::with_capacity(128_000),
            |mut local_vec, (&fwd_start, &rev_start)| {
                if let Some((f_id, f_tag, f_nt, f_phred)) =
                    parse_fastq_record(&fwd_mmap, fwd_start)
                    && let Some((r_id, r_tag, r_nt_rev, r_phred_rev)) =
                        parse_fastq_record(&rev_mmap, rev_start)
                    && f_id == r_id
                {
                    let f_barcode = f_tag.rsplit(|&b| b == b':').next().unwrap();
                    let r_barcode = r_tag.rsplit(|&b| b == b':').next().unwrap();

                    if f_barcode == r_barcode {
                        let r_nt = &reverse_complement(r_nt_rev);
                        let mut r_phred = r_phred_rev.to_vec();
                        r_phred.reverse();

                        // fwd primer + buffer + linker
                        let f_start = 21 + 4 + 60; // 85
                        let r_start = 1;

                        let merged =
                            merge_reads(&f_nt[f_start..], &r_nt[r_start..], 81, 4)
                                .unwrap_or_default();

                        let f_aa = translate(&f_nt[f_start..]);
                        let r_aa = translate(&r_nt[r_start..]);
                        let m_aa = translate(&merged);

                        let has_stop = f_aa.iter().any(|&c| c == b'1' || c == b'3')
                            || r_aa.iter().any(|&c| c == b'1' || c == b'3');

                        let is_productive = bool_as_char(!has_stop);

                        let has_f_cdr1 = bool_as_char(
                            f_aa[20..35].windows(CDR1.len()).any(|c| c == CDR1),
                        );
                        let has_r_cdr1 = bool_as_char(
                            r_aa[0..15].windows(CDR1.len()).any(|c| c == CDR1),
                        );
                        let has_f_cdr2_wt = bool_as_char(
                            f_aa[40..].windows(CDR2_WT.len()).any(|c| c == CDR2_WT),
                        );
                        let has_r_cdr2_wt = bool_as_char(
                            r_aa[20..35].windows(CDR2_WT.len()).any(|c| c == CDR2_WT),
                        );
                        let has_f_cdr2_c5 = bool_as_char(
                            f_aa[40..].windows(CDR2_C5.len()).any(|c| c == CDR2_C5),
                        );
                        let has_r_cdr2_c5 = bool_as_char(
                            r_aa[20..35].windows(CDR2_C5.len()).any(|c| c == CDR2_C5),
                        );

                        let cdr3_aa = if let Some(nt) =
                            r_aa[60..].windows(CDR3_NT.len()).position(|c| c == CDR3_NT)
                            && let Some(ct_offset) = r_aa[60 + nt..]
                                .windows(CDR3_CT.len())
                                .position(|c| c == CDR3_CT)
                        {
                            let nt = 60 + nt;
                            &r_aa[nt..nt + ct_offset + CDR3_CT.len()]
                        } else {
                            b""
                        };

                        // START writing

                        local_vec.extend_from_slice(f_barcode);
                        local_vec.push(b',');

                        let mut f_read_details = f_tag.split(|&b| b == b':');
                        local_vec.extend_from_slice(f_read_details.next().unwrap());
                        local_vec.push(b',');
                        local_vec.extend_from_slice(f_read_details.next().unwrap());
                        local_vec.push(b',');
                        local_vec.extend_from_slice(f_read_details.next().unwrap());
                        local_vec.push(b',');

                        let mut r_read_details = r_tag.split(|&b| b == b':');
                        local_vec.extend_from_slice(r_read_details.next().unwrap());
                        local_vec.push(b',');
                        local_vec.extend_from_slice(r_read_details.next().unwrap());
                        local_vec.push(b',');
                        local_vec.extend_from_slice(r_read_details.next().unwrap());
                        local_vec.push(b',');

                        local_vec.extend_from_slice(f_tag);
                        local_vec.push(b',');
                        local_vec.extend_from_slice(r_tag);
                        local_vec.push(b',');

                        local_vec.push(b'"');
                        local_vec.extend_from_slice(f_phred);
                        local_vec.push(b'"');

                        local_vec.push(b',');

                        local_vec.push(b'"');
                        local_vec.extend_from_slice(&r_phred);
                        local_vec.push(b'"');

                        local_vec.push(b',');
                        local_vec.extend_from_slice(f_nt);
                        local_vec.push(b',');
                        local_vec.extend_from_slice(r_nt);
                        local_vec.push(b',');
                        local_vec.extend_from_slice(&merged);
                        local_vec.push(b',');

                        local_vec.extend_from_slice(&f_aa);
                        local_vec.push(b',');

                        local_vec.extend_from_slice(&r_aa);
                        local_vec.push(b',');
                        local_vec.extend_from_slice(&m_aa);
                        local_vec.push(b',');

                        local_vec.extend_from_slice(cdr3_aa);
                        local_vec.push(b',');
                        local_vec.push(has_f_cdr1);
                        local_vec.push(b',');
                        local_vec.push(has_r_cdr1);
                        local_vec.push(b',');
                        local_vec.push(has_f_cdr2_wt);
                        local_vec.push(b',');
                        local_vec.push(has_r_cdr2_wt);
                        local_vec.push(b',');
                        local_vec.push(has_f_cdr2_c5);
                        local_vec.push(b',');
                        local_vec.push(has_r_cdr2_c5);
                        local_vec.push(b',');
                        local_vec.push(is_productive);
                        local_vec.push(b'\n');
                    }
                }

                local_vec
            },
        )
        .reduce(
            || Vec::<u8>::with_capacity(512_000),
            |mut vec1, vec2| {
                vec1.extend(vec2);
                vec1
            },
        );

    println!("Processing finished in {:?}", start_time.elapsed());

    let lib_name = fwd_path
        .rsplit('/')
        .next()
        .unwrap()
        .split('_')
        .next()
        .unwrap();
    let file_name = format!("csvs/{}_df.csv", &lib_name);
    println!("Saving at {}", file_name);
    let mut file = File::create(file_name).unwrap();

    file.write_all(b"barcode,f_read_num,f_filter_flag,f_ctrl_num,r_read_num,r_filter_flag,r_ctrl_num,f_tag,r_tag,f_phred,r_phred,f_nt,r_nt,merged,f_aa,r_aa,merged_aa,cdr3_aa,has_f_cdr1,has_r_cdr1,has_f_cdr2_wt,has_r_cdr2_wt,has_f_cdr2_c5,has_r_cdr2_c5,is_productive\n")
        .expect("Failed to write header");

    file.write_all(&seqs).expect("Failed to write data");
    println!("Finished.");
    Ok(())
}

// Finds the start byte index of every 4th line (each FASTQ record).
fn get_record_bounds(mmap: &[u8]) -> Vec<usize> {
    // Pre-allocate to prevent reallocation. A typical FASTQ record is > 150 bytes.
    let mut bounds = Vec::with_capacity(mmap.len() / 150 + 1);
    bounds.push(0); // First record starts at byte 0

    let mut count = 0;
    let mut offset = 0;

    // `slice::split` is heavily optimized in the standard library (uses SIMD internally)
    for chunk in mmap.split(|&b| b == b'\n') {
        count += 1;
        offset += chunk.len() + 1; // +1 to account for the '\n' we split on

        // Every 4 lines, record the offset as the start of a new record.
        // Ensure we don't push an out-of-bounds index (e.g., handling trailing empty lines).
        if count % 4 == 0 && offset < mmap.len() {
            bounds.push(offset);
        }
    }
    bounds
}

fn codon_to_aa(codon: &[u8]) -> u8 {
    match codon {
        b"ATA" | b"ATC" | b"ATT" => b'I',
        b"ATG" => b'M',
        b"ACA" | b"ACC" | b"ACG" | b"ACT" => b'T',
        b"AAC" | b"AAT" => b'N',
        b"AAA" | b"AAG" => b'K',
        b"AGC" | b"AGT" => b'S',
        b"AGA" | b"AGG" => b'R',
        b"CTA" | b"CTC" | b"CTG" | b"CTT" | b"TTA" | b"TTG" => b'L',
        b"CCA" | b"CCC" | b"CCG" | b"CCT" => b'P',
        b"CAC" | b"CAT" => b'H',
        b"CAA" | b"CAG" => b'Q',
        b"CGA" | b"CGC" | b"CGG" | b"CGT" => b'R',
        b"GTA" | b"GTC" | b"GTG" | b"GTT" => b'V',
        b"GCA" | b"GCC" | b"GCG" | b"GCT" => b'A',
        b"GAC" | b"GAT" => b'D',
        b"GAA" | b"GAG" => b'E',
        b"GGA" | b"GGC" | b"GGG" | b"GGT" => b'G',
        b"TCA" | b"TCC" | b"TCG" | b"TCT" => b'S',
        b"TTC" | b"TTT" => b'F',
        b"TAC" | b"TAT" => b'Y',
        b"TGC" | b"TGT" => b'C',
        b"TGG" => b'W',
        b"TAA" => b'1',
        b"TAG" => b'Q', // due to the use of e.coli TG1
        b"TGA" => b'3',
        _ => b'X',
    }
}

// Accepts the `nt_seq` byte slice directly from the previous FASTQ parser
fn translate(seq: &[u8]) -> Vec<u8> {
    seq.chunks_exact(3).map(codon_to_aa).collect()
}

#[inline(always)]
fn reverse_complement(seq: &[u8]) -> Vec<u8> {
    seq.iter()
        .map(|&b| match b {
            b'A' => b'T',
            b'C' => b'G',
            b'G' => b'C',
            b'T' => b'A',
            b'N' => b'N',
            b'a' => b't',
            b'c' => b'g',
            b'g' => b'c',
            b't' => b'a',
            b'n' => b'n',
            _ => b,
        })
        .rev()
        .collect()
}

#[inline(always)]
fn bool_as_char(flag: bool) -> u8 {
    if flag { b'1' } else { b'0' }
}

#[inline(always)]
fn parse_fastq_record(mmap: &[u8], start: usize) -> Option<(&[u8], &[u8], &[u8], &[u8])> {
    let mut pos = start;

    // Helper closure to read the next line and advance the position pointer
    let mut next_line = || -> Option<&[u8]> {
        if pos >= mmap.len() {
            return None;
        }

        // Find the next newline character
        let end = mmap[pos..]
            .iter()
            .position(|&b| b == b'\n')
            .map(|p| pos + p)
            .unwrap_or(mmap.len());

        let line = &mmap[pos..end];
        pos = end + 1; // Advance past the '\n'
        Some(line)
    };

    // 1. Read Line 1 (Header)
    let line1 = next_line()?;

    // 2. Read Line 2 (nt_seq)
    let nt_seq = next_line()?;

    // 3. Read Line 3 (Skip it)
    let _line3 = next_line()?;

    // 4. Read Line 4 (phred_score)
    let phred_score = next_line()?;

    // Split Line 1 by whitespace to get seq_id and seq_tag
    let mut l1_parts = line1.split(|b| b.is_ascii_whitespace());

    let seq_id = l1_parts.next()?; // e.g. b"@M02102:575:000000000-JJTYT:1:1101:16544:1639"
    let seq_tag = l1_parts.next()?; // e.g. b"2:Y:0:CAGAGGCA+CTCTCTAT"

    Some((seq_id, seq_tag, nt_seq, phred_score))
}

fn merge_reads(
    fwd: &[u8],
    rev: &[u8],
    min_overlap: usize,
    max_errors: usize,
) -> Option<Vec<u8>> {
    let n = fwd.len();
    let m = rev.len();

    // We start from the maximum possible overlap and shrink down to min_overlap
    for overlap_len in (min_overlap..=n.min(m)).rev() {
        let fwd_suffix = &fwd[n - overlap_len..];
        let rev_prefix = &rev[..overlap_len];

        let errors = fwd_suffix
            .iter()
            .zip(rev_prefix.iter())
            .filter(|(a, b)| a != b)
            .count();

        if errors <= max_errors {
            let mut merged = fwd.to_vec();
            merged.extend_from_slice(&rev[overlap_len..]);
            return Some(merged);
        }
    }
    None
}
