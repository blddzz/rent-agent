"""Save a browser session after the user manually signs in to a rental site."""

import argparse

from filelock import Timeout

from app.integrations import browser_sources
from app.integrations.browser_sources import CITY_CODES, CITY_NAMES, LABELS
from app.integrations.listing_source_errors import ListingSourceError


def main() -> int:
    parser = argparse.ArgumentParser(description="手动登录租房平台并保存本地会话。")
    parser.add_argument(
        "--provider", choices=("beike", "anjuke", "lianjia"), required=True
    )
    parser.add_argument(
        "--city", required=True, help="城市名或城市代码，例如 杭州 或 hz"
    )
    args = parser.parse_args()
    provider = args.provider
    code = CITY_CODES.get(args.city.strip(), args.city.strip().lower())
    if code not in CITY_NAMES:
        parser.error("该城市暂不支持。")

    city = CITY_NAMES[code]
    print(f"将在可见浏览器打开{LABELS[provider]}的{city}租房列表。")

    def wait_for_user() -> None:
        input("请在浏览器中手动登录或完成验证。看到房源和月租后，回到终端按 Enter：")

    try:
        result = browser_sources.connection_manager.verify_and_save_cookies(
            provider,
            code,
            parse_html=browser_sources.parse_provider_html,
            on_waiting=wait_for_user,
        )
    except (EOFError, KeyboardInterrupt):
        print("\n已取消会话设置。")
        return 1
    except Timeout:
        print("该平台登录目录正在使用。请在网页中连接平台，或关闭后端后重试此命令。")
        return 1
    except ListingSourceError as error:
        print(str(error))
        return 1
    except Exception as error:
        print(f"无法保存会话。请检查本机浏览器和目录权限（{type(error).__name__}）。")
        return 1
    if result is None:
        print("已取消会话设置。")
        return 1
    print(f"已保存 {result.cookie_count} 个 Cookie 到 {result.cookie_file}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
