"""
ai_utils.py
-----------
Shared utilities for multi-provider AI request handling.

Key helpers:
  pick_first_valid_response
    - Runs a list of asyncio tasks that each return (provider, text, elapsed).
    - Returns the first task whose text does NOT start with "Error:".
    - If all tasks fail, returns the last error result so callers can still respond.
    - Cancels any still-running tasks before returning.

  pick_first_valid_vendor_response
    - Same but for vendor tasks that return StandardizedResponse objects.
    - Falls through on task exceptions or when response.success is False.
"""

import asyncio
import logging

logger = logging.getLogger(__name__)


async def pick_first_valid_response(tasks: list) -> tuple:
    """
    Given a list of asyncio.Task objects each returning (provider_name, response_text, elapsed_sec),
    wait for tasks one by one (fastest first) and return the first result whose text does NOT
    start with 'Error:'.

    If every task fails, the last error result is returned so the caller can still handle it.
    All remaining tasks are cancelled before returning.

    Args:
        tasks: list of asyncio.Task, each resolving to (str, str, float)

    Returns:
        tuple: (provider_name, response_text, elapsed_sec)
    """
    remaining = list(tasks)
    last_result = None

    while remaining:
        done, remaining = await asyncio.wait(remaining, return_when=asyncio.FIRST_COMPLETED)
        task = done.pop()
        result = await task
        last_result = result
        prov, text, elapsed = result
        if not str(text).startswith("Error:"):
            # Valid response — cancel the rest and return
            for t in remaining:
                t.cancel()
            logger.info(f"[ai_utils] Valid response from '{prov}' in {elapsed:.3f}s")
            return result
        logger.warning(f"[ai_utils] '{prov}' returned error, trying next provider...")

    # All tasks exhausted — return last (error) result
    if last_result:
        logger.error(f"[ai_utils] All providers failed. Last error from '{last_result[0]}'")
    return last_result


async def pick_first_valid_vendor_response(tasks: list):
    """
    Given a list of asyncio.Task objects each returning a StandardizedResponse (or raising),
    wait for tasks one by one (fastest first) and return the first result whose .success is True.

    If every task fails, the last result/exception is re-raised.
    All remaining tasks are cancelled before returning.

    Args:
        tasks: list of asyncio.Task, each resolving to a StandardizedResponse (or raising)

    Returns:
        StandardizedResponse
    """
    remaining = list(tasks)
    last_exception = None
    last_result = None

    while remaining:
        done, remaining = await asyncio.wait(remaining, return_when=asyncio.FIRST_COMPLETED)
        task = done.pop()
        try:
            result = await task
            last_result = result
            if getattr(result, "success", True):
                # Valid response — cancel the rest and return
                for t in remaining:
                    t.cancel()
                logger.info(f"[ai_utils] Valid vendor response received")
                return result
            logger.warning(f"[ai_utils] Vendor task returned success=False, trying next provider...")
        except Exception as e:
            last_exception = e
            logger.warning(f"[ai_utils] Vendor task raised exception: {e}, trying next provider...")

    # All tasks exhausted
    for t in remaining:
        t.cancel()
    if last_result is not None:
        logger.error(f"[ai_utils] All vendor providers failed. Returning last result.")
        return last_result
    if last_exception:
        raise last_exception
    raise RuntimeError("All vendor providers failed with no results")
