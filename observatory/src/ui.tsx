import type { ButtonHTMLAttributes, HTMLAttributes } from 'react';
import { Slot } from '@radix-ui/react-slot';
import { clsx, type ClassValue } from 'clsx';
import { twMerge } from 'tailwind-merge';

export function cn(...values: ClassValue[]) { return twMerge(clsx(values)); }

export function Button({className, asChild, ...props}: ButtonHTMLAttributes<HTMLButtonElement> & {asChild?:boolean}) {
  const Component = asChild ? Slot : 'button';
  return <Component className={cn('control inline-flex items-center justify-center gap-2', className)} {...props}/>;
}

export function Panel({className,...props}:HTMLAttributes<HTMLElement>) {
  return <section className={cn('panel min-w-0',className)} {...props}/>;
}
