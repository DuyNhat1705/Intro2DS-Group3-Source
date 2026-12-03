import json
import logging
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

# Các khoảng arXiv ID cần thu thập; start_id/end_id là phần số sau dấu chấm.
ARXIV_ID_RANGES = [
    {"year": 2026, "month": 9, "start_id": "27834", "end_id": "32833"},
    {"year": 2026, "month": 9, "start_id": "17834", "end_id": "22833"},
    {"year": 2026, "month": 8, "start_id": "14007", "end_id": "19006"},
    {"year": 2026, "month": 8, "start_id": "04007", "end_id": "09006"},
    {"year": 2025, "month": 11, "start_id": "06709", "end_id": "11708"},
]

import arxiv
import requests

if __package__:
    from .utils import DATA_DIR, get_paper_dir
else:
    from utils import DATA_DIR, get_paper_dir

# log hiển thị thời gian thực và mức độ thông báo
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

# giới hạn request và thông số retry
MIN_DELAY_SECONDS = 3.0
MAX_RETRIES = 5
BACKOFF_FACTOR = 2.0
RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}


_ARXIV_CLIENT = arxiv.Client(
    page_size=100,
    delay_seconds=MIN_DELAY_SECONDS,
    num_retries=1,
)

# Lưu lại thời điểm gọi API gần nhất để kiểm soát delay giữa các request
_last_request_time: float = 0.0


def _respect_rate_limit(min_delay: float = MIN_DELAY_SECONDS) -> None:
    global _last_request_time
    elapsed = time.time() - _last_request_time
    if elapsed < min_delay:
        time.sleep(min_delay - elapsed)
    _last_request_time = time.time()


def _strip_version(arxiv_id: str) -> str:
    return re.sub(r"v\d+$", "", arxiv_id.strip())


def _extract_version_num(entry_id_or_url: str) -> int:
    match = re.search(r"v(\d+)$", entry_id_or_url.strip())
    return int(match.group(1)) if match else 1


def _fetch_arxiv_results_with_retry(
    id_list: List[str],
    progress_prefix: str = "",
) -> List[arxiv.Result]:
    # max_results mặc định của arxiv.Search là 100: đặt bằng số id để batch không bị cắt bớt
    search = arxiv.Search(id_list=id_list, max_results=len(id_list))

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            _respect_rate_limit()
            return list(_ARXIV_CLIENT.results(search))

        except arxiv.HTTPError as e:
            status_code = getattr(e, "status", None)
            wait_time = MIN_DELAY_SECONDS * (BACKOFF_FACTOR ** attempt)

            # Kiểm tra mã lỗi HTTP
            if status_code == 429:
                logger.warning(
                    f"{progress_prefix}[HTTP 429] Rate limit reached while fetching {id_list}. "
                    f"Retrying ({attempt}/{MAX_RETRIES}) in {wait_time:.1f}s..."
                )
            elif status_code == 503:
                logger.warning(
                    f"{progress_prefix}[HTTP 503] arXiv was unavailable while fetching {id_list}. "
                    f"Retrying ({attempt}/{MAX_RETRIES}) in {wait_time:.1f}s..."
                )
            elif status_code in RETRYABLE_STATUS_CODES:
                logger.warning(
                    f"{progress_prefix}[HTTP {status_code}] Server error while fetching {id_list}. "
                    f"Retrying ({attempt}/{MAX_RETRIES}) in {wait_time:.1f}s..."
                )
            else:
                # Các lỗi 400, 404 thì báo lỗi và dừng luôn không retry
                logger.error(f"{progress_prefix}[HTTP {status_code}] Failed to fetch {id_list}: {e}")
                raise

            if attempt == MAX_RETRIES:
                logger.error(f"{progress_prefix}Retry limit reached for {id_list} (HTTP {status_code}).")
                raise
            time.sleep(wait_time)

        except (requests.exceptions.RequestException, ConnectionError, TimeoutError) as e:
            # lỗi mất kết nối mạng/timeout giữa chừng
            wait_time = MIN_DELAY_SECONDS * (BACKOFF_FACTOR ** attempt)
            logger.warning(
                f"{progress_prefix}[Network error] {e}. Retrying ({attempt}/{MAX_RETRIES}) in {wait_time:.1f}s..."
            )
            if attempt == MAX_RETRIES:
                logger.error(f"{progress_prefix}Failed to fetch {id_list} after {MAX_RETRIES} attempts.")
                raise
            time.sleep(wait_time)

        except Exception as e:
            wait_time = MIN_DELAY_SECONDS * (BACKOFF_FACTOR ** attempt)
            logger.warning(
                f"{progress_prefix}[Error] {e}. Retrying ({attempt}/{MAX_RETRIES}) in {wait_time:.1f}s..."
            )
            if attempt == MAX_RETRIES:
                raise
            time.sleep(wait_time)

    return []


def get_entry_discovery(
    arXiv_id: str,
    current_idx: Optional[int] = None,
    total_count: Optional[int] = None,
) -> Dict[str, Any]:
    base_id = _strip_version(arXiv_id)

    progress_prefix = f"[{current_idx}/{total_count}] " if (current_idx and total_count) else ""

    logger.info(f"{progress_prefix}Fetching metadata for {base_id}...")


    latest_results = _fetch_arxiv_results_with_retry([base_id], progress_prefix=progress_prefix)
    if not latest_results:
        raise ValueError(f"{progress_prefix}Paper not found: {base_id}")

    latest_paper = latest_results[0]

    # Hậu tố vN ở entry_id của bản mới nhất chính là tổng số version của bài báo
    num_versions = _extract_version_num(latest_paper.entry_id)

    version_results: List[arxiv.Result] = []
    if num_versions > 1:
        # Nếu có nhiều version, gom toàn bộ ID từ v1 -> vN vào 1 lần gọi API để lấy ngày của từng bản
        version_ids = [f"{base_id}v{v}" for v in range(1, num_versions + 1)]
        logger.info(f"{progress_prefix}Fetching revision dates for {base_id} ({num_versions} versions)...")
        version_results = _fetch_arxiv_results_with_retry(version_ids, progress_prefix=progress_prefix)

    metadata = _build_metadata(base_id, latest_paper, version_results)
    logger.info(
        f"{progress_prefix}Fetched {base_id} (v{num_versions}, submitted {metadata['submission_date']}, "
        f"{len(metadata['revised_dates'])} revisions)."
    )
    return metadata


def _build_metadata(base_id: str, latest_paper: arxiv.Result, version_results: List[arxiv.Result]) -> Dict[str, Any]:
    """Dựng metadata từ bản mới nhất và (nếu có nhiều version) kết quả v1..vN; dùng chung cho bản đơn và batch."""
    num_versions = _extract_version_num(latest_paper.entry_id)

    # Lấy submission_date và revised_dates
    if num_versions == 1:
        submission_date = latest_paper.published.date().isoformat() if latest_paper.published else ""
        revised_dates: List[str] = []
    else:
        # Sắp xếp lại các version theo thứ tự
        version_results_sorted = sorted(
            version_results,
            key=lambda r: _extract_version_num(r.entry_id),
        )


        # Trích xuất ngày của từng version sang YYYY-MM-DD
        version_dates: List[str] = []
        for res in version_results_sorted:
            dt = res.updated or res.published
            if dt:
                version_dates.append(dt.date().isoformat())

        if version_dates:
            # Bản v1 là ngày nộp ban đầu, từ v2 trở đi là các ngày chỉnh sửa (revised_dates)
            submission_date = version_dates[0]
            revised_dates = version_dates[1:]
        else:
            # Fallback nếu API không trả đủ danh sách version
            submission_date = latest_paper.published.date().isoformat() if latest_paper.published else ""
            revised_dates = (
                [latest_paper.updated.date().isoformat()]
                if (latest_paper.updated and latest_paper.updated != latest_paper.published)
                else []
            )

    # lấy venue, không có thì để None 
    venue: Optional[str] = latest_paper.journal_ref if latest_paper.journal_ref else None


    clean_title = re.sub(r"\s+", " ", latest_paper.title).strip() if latest_paper.title else ""
    clean_abstract = re.sub(r"\s+", " ", latest_paper.summary).strip() if latest_paper.summary else ""


    metadata: Dict[str, Any] = {
        "arxiv_id": base_id,
        "title": clean_title,
        "authors": [author.name for author in latest_paper.authors],
        "submission_date": submission_date,
        "revised_dates": revised_dates,
        "venue": venue,
        "num_versions": num_versions,
        "categories": list(latest_paper.categories) if latest_paper.categories else [],
        "abstract": clean_abstract,
    }
    return metadata


# Số id tối đa trong một request id_list (giới hạn 1 trang kết quả của _ARXIV_CLIENT)
BATCH_SIZE = 100


def _chunks(items: List[str], size: int) -> List[List[str]]:
    return [items[i:i + size] for i in range(0, len(items), size)]


def get_entry_discovery_batch(arXiv_ids: List[str]) -> Dict[str, Optional[Dict[str, Any]]]:
    """Metadata của nhiều bài với ít request: {base_id: metadata | None (không tìm thấy)}.

    Một request cho bản mới nhất của mỗi BATCH_SIZE bài, cộng các request gom v1..vN của
    những bài có nhiều version. Kết quả giống get_entry_discovery từng bài.
    arXiv trả kết quả theo relevance (không theo thứ tự id) và bỏ qua id không tồn tại,
    nên kết quả được ghép theo short id.
    """
    base_ids = list(dict.fromkeys(_strip_version(a) for a in arXiv_ids))
    if not base_ids:
        return {}

    latest: Dict[str, arxiv.Result] = {}
    for chunk in _chunks(base_ids, BATCH_SIZE):
        for res in _fetch_arxiv_results_with_retry(chunk, progress_prefix=f"[batch {chunk[0]}..] "):
            latest[_strip_version(res.get_short_id())] = res

    # Gom v1..vN của mọi bài nhiều version trong batch vào ít request nhất có thể
    version_ids = [f"{b}v{v}" for b, res in latest.items()
                   for v in range(1, _extract_version_num(res.entry_id) + 1)
                   if _extract_version_num(res.entry_id) > 1]
    versions: Dict[str, List[arxiv.Result]] = {}
    for chunk in _chunks(version_ids, BATCH_SIZE):
        for res in _fetch_arxiv_results_with_retry(chunk, progress_prefix=f"[versions {chunk[0]}..] "):
            versions.setdefault(_strip_version(res.get_short_id()), []).append(res)

    out = {b: _build_metadata(b, latest[b], versions.get(b, [])) if b in latest else None for b in base_ids}
    logger.info(
        f"Batch {base_ids[0]}..{base_ids[-1]}: found {len(latest)}/{len(base_ids)} papers, "
        f"{len(version_ids)} id version."
    )
    return out


def save_metadata(arXiv_id: str, metadata: Dict[str, Any]) -> Path:
    base_id = _strip_version(arXiv_id)
   
    paper_dir = get_paper_dir(base_id)
    paper_dir.mkdir(parents=True, exist_ok=True)

    output_path = paper_dir / "metadata.json"
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=4)

    return output_path


def process_batch_metadata(
    arxiv_ids: List[str],
    skip_existing: bool = True,
    state_file: Optional[Path] = None,
) -> List[Dict[str, Any]]:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    total = len(arxiv_ids)
    papers_table: List[Dict[str, Any]] = []
    success_count = 0
    fail_count = 0
    skipped_count = 0


    if state_file is None:
        state_file = DATA_DIR / "metadata_crawl_state.json"

    logger.info(f"Fetching metadata for {total} papers...")

    for idx, raw_id in enumerate(arxiv_ids, start=1):
        base_id = _strip_version(raw_id)
        
        progress_str = f"[{idx}/{total} - {(idx / total) * 100:.1f}%]"

        paper_dir = get_paper_dir(base_id)
        metadata_file = paper_dir / "metadata.json"

        # Kiểm tra lưu state: nếu bài này đã có file metadata.json hợp lệ thì đọc lên luôn, không gọi API lại
        if skip_existing and metadata_file.exists():
            try:
                with open(metadata_file, "r", encoding="utf-8") as f:
                    existing_meta = json.load(f)
                if existing_meta.get("arxiv_id") and existing_meta.get("title"):
                    papers_table.append(existing_meta)
                    skipped_count += 1
                    success_count += 1
                    logger.info(f"{progress_str} Skipping {base_id} (metadata.json already exists).")
                    continue
            except Exception as e:
                logger.warning(f"{progress_str} Could not read existing metadata for {base_id} ({e}). Fetching it again...")

        
        try:
            metadata = get_entry_discovery(base_id, current_idx=idx, total_count=total)
            save_metadata(base_id, metadata)
            papers_table.append(metadata)
            success_count += 1

            # Cập nhật file state sau mỗi bài thành công để biết lần chạy gần nhất dừng ở đâu
            state_data = {
                "last_processed_id": base_id,
                "current_index": idx,
                "total": total,
                "success_count": success_count,
                "fail_count": fail_count,
                "skipped_count": skipped_count,
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
            }
            with open(state_file, "w", encoding="utf-8") as sf:
                json.dump(state_data, sf, ensure_ascii=False, indent=4)

        except Exception as e:
            fail_count += 1
            logger.error(f"{progress_str} Failed to fetch {base_id}: {e}")

    papers_table_path = DATA_DIR / "papers.json"
    with open(papers_table_path, "w", encoding="utf-8") as pf:
        json.dump(papers_table, pf, ensure_ascii=False, indent=4)

    logger.info(
        f"Finished: {success_count}/{total} papers "
        f"(fetched: {success_count - skipped_count}, already present: {skipped_count}, failed: {fail_count})."
    )
    return papers_table


if __name__ == "__main__":
    id_list: List[str] = []
    for id_range in ARXIV_ID_RANGES:
        year = int(id_range["year"])
        month = int(id_range["month"])
        start_id = int(id_range["start_id"])
        end_id = int(id_range["end_id"])

        if not 1 <= month <= 12:
            raise ValueError(f"Invalid month in ARXIV_ID_RANGES: {month}")
        if start_id > end_id:
            raise ValueError(
                f"start_id is greater than end_id for range {id_range}"
            )

        arxiv_prefix = f"{year % 100:02d}{month:02d}"
        id_list.extend(
            f"{arxiv_prefix}.{number:05d}"
            for number in range(start_id, end_id + 1)
        )

    logger.info("Total arXiv IDs across the ranges: %d", len(id_list))
    results = process_batch_metadata(id_list, skip_existing=True)
