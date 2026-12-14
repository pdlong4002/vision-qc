import { useOutletContext } from 'react-router'
import type { Product } from '../api'

/** The product loaded by ProductLayout, for its tab pages. */
export const useProduct = () => useOutletContext<Product>()
